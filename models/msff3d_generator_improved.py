# ============================================================
# XOCT Improved: msff3d_generator_improved.py
# 
# Changes over original msff3d_generator.py:
#   1. CAM (Channel Attention Module) replaced by CBAM3D
#      - CBAM3D adds a spatial attention branch on top of channel attention
#      - This lets the model focus on WHERE vessels are, not just which
#        feature maps matter
#   2. SwinBlock3D inserted at the bottleneck
#      - Swin-style shifted window self-attention over 3D feature volumes
#      - Captures long-range vascular dependencies that convolutions miss
#      - Implemented without external dependencies (pure PyTorch)
#   3. All other blocks (MSFF, skip connections, norms) unchanged
#      so this is a drop-in replacement for UNet3DMSFF
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.checkpoint import checkpoint


# ─────────────────────────────────────────────
# Helpers (unchanged from original)
# ─────────────────────────────────────────────

class Identity(nn.Module):
    def forward(self, x):
        return x


def get_norm_func(norm, ch):
    if norm == 'batch':
        return nn.BatchNorm3d(ch, affine=True, track_running_stats=True)
    elif norm == 'instance':
        return nn.InstanceNorm3d(ch, affine=False, track_running_stats=False)
    elif norm == 'group':
        return nn.GroupNorm(8, ch, affine=True)
    else:
        return Identity()


class ConvBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1,
                 groups=1, norm='group', act_out=True):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size,
                              padding=padding, groups=groups, bias=False)
        self.norm = get_norm_func(norm, out_channels)
        self.act_out = act_out

    def forward(self, x):
        out = self.norm(self.conv(x))
        if self.act_out:
            out = F.leaky_relu(out, 0.2, inplace=True)
        return out


class ConvResidualBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1, norm='group',
                 force_skip=False, scale=1.):
        super().__init__()
        self.scale = scale
        self.conv1 = ConvBlock3D(in_channels, out_channels, groups=groups,
                                 norm=norm, act_out=False)
        self.shortcut = None
        if in_channels != out_channels or force_skip:
            self.shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        if self.shortcut is not None:
            identity = self.shortcut(identity)
        out = F.leaky_relu(out + identity * self.scale, 0.2, inplace=True)
        return out


class ConvBlock3DMSFF(nn.Module):
    """Multi-Scale Feature Fusion block (unchanged from original)."""
    def __init__(self, in_channels, out_channels, norm, act_out=True):
        super().__init__()
        h = out_channels // 2
        self.conv333   = ConvBlock3D(in_channels, h, (3,3,3), (1,1,1), norm=norm)
        self.conv311   = ConvBlock3D(in_channels, h, (3,1,1), (1,0,0), norm=norm)
        self.conv131   = ConvBlock3D(in_channels, h, (1,3,1), (0,1,0), norm=norm)
        self.conv113   = ConvBlock3D(in_channels, h, (1,1,3), (0,0,1), norm=norm)
        self.convdw555 = ConvBlock3D(in_channels, h, (5,5,5), (2,2,2), groups=h, norm=norm)
        self.conv111   = ConvBlock3D(h * 5, out_channels, (1,1,1), 0, norm=norm, act_out=act_out)

    def forward(self, x):
        feats = [self.conv333(x), self.conv311(x), self.conv131(x),
                 self.conv113(x), self.convdw555(x)]
        return self.conv111(torch.cat(feats, dim=1))


# ─────────────────────────────────────────────
# Improvement 1: CBAM3D  (replaces CAM)
# Adds spatial attention on top of channel attention so the
# network learns both WHAT features matter and WHERE in the
# volume to focus – important for locating fine retinal vessels.
# ─────────────────────────────────────────────

class ChannelAttention3D(nn.Module):
    """Squeeze-and-Excitation style channel attention (same as original CAM)."""
    def __init__(self, dim, ratio=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        mid = max(1, dim // ratio)
        shared = [nn.Conv3d(dim, mid, 1, bias=False),
                  nn.LeakyReLU(0.2, inplace=True),
                  nn.Conv3d(mid, dim, 1, bias=False)]
        self.fc = nn.Sequential(*shared)

    def forward(self, x):
        avg_w = self.fc(self.avg_pool(x))
        max_w = self.fc(self.max_pool(x))
        return x * torch.sigmoid(avg_w + max_w)


class SpatialAttention3D(nn.Module):
    """
    Spatial attention: pool across channels → convolve → sigmoid gate.
    Tells the network WHERE in (D, H, W) to focus.
    """
    def __init__(self, kernel_size=7):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv3d(2, 1, kernel_size, padding=pad, bias=False)

    def forward(self, x):
        avg_map = x.mean(dim=1, keepdim=True)
        max_map, _ = x.max(dim=1, keepdim=True)
        spatial_w = torch.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * spatial_w


class CBAM3D(nn.Module):
    """
    Convolutional Block Attention Module (3D).
    Sequential: Channel Attention → Spatial Attention.
    Drop-in replacement for the original CAM.
    """
    def __init__(self, dim, ratio=8, spatial_kernel=7):
        super().__init__()
        self.channel_att = ChannelAttention3D(dim, ratio)
        self.spatial_att = SpatialAttention3D(spatial_kernel)

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


# ─────────────────────────────────────────────
# Improvement 2: Swin-style 3D Window Attention
# Inserted at the bottleneck to capture long-range
# dependencies across retinal layers without the O(N²) cost
# of full self-attention.
# ─────────────────────────────────────────────

def window_partition_3d(x, ws):
    """
    Partition (B, C, D, H, W) into non-overlapping windows of size ws³.
    Returns (num_windows*B, ws, ws, ws, C).
    """
    B, C, D, H, W = x.shape
    x = x.permute(0, 2, 3, 4, 1)               # (B, D, H, W, C)
    x = x.view(B, D//ws, ws, H//ws, ws, W//ws, ws, C)
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
    windows = windows.view(-1, ws, ws, ws, C)   # (nW*B, ws, ws, ws, C)
    return windows


def window_reverse_3d(windows, ws, D, H, W):
    """Reverse of window_partition_3d."""
    B = int(windows.shape[0] / (D * H * W / ws**3))
    x = windows.view(B, D//ws, H//ws, W//ws, ws, ws, ws, -1)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
    x = x.view(B, D, H, W, -1).permute(0, 4, 1, 2, 3)  # (B, C, D, H, W)
    return x


class WindowAttention3D(nn.Module):
    """
    3D window-based multi-head self-attention.
    Relative position bias included for spatial awareness.
    """
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.ws  = window_size   # scalar (same for D, H, W)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias table: (2W-1)^3 × num_heads
        self.rel_pos_bias_table = nn.Parameter(
            torch.zeros((2*window_size-1)**3, num_heads))
        nn.init.trunc_normal_(self.rel_pos_bias_table, std=0.02)

        # Precompute relative position index
        coords = torch.stack(torch.meshgrid(
            [torch.arange(window_size)]*3, indexing='ij'))   # (3, W, W, W)
        coords_flat = coords.flatten(1)                       # (3, W³)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]  # (3, W³, W³)
        rel = rel.permute(1, 2, 0).contiguous()              # (W³, W³, 3)
        rel[:, :, 0] += window_size - 1
        rel[:, :, 1] += window_size - 1
        rel[:, :, 2] += window_size - 1
        rel[:, :, 0] *= (2*window_size-1)**2
        rel[:, :, 1] *= (2*window_size-1)
        self.register_buffer('rel_pos_idx', rel.sum(-1))      # (W³, W³)

        self.qkv  = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax   = nn.Softmax(dim=-1)

    def forward(self, x):
        """x: (nW*B, ws³, C)"""
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)                               # each (B_, nH, N, hd)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        bias = self.rel_pos_bias_table[self.rel_pos_idx.view(-1)]
        bias = bias.view(N, N, -1).permute(2, 0, 1).unsqueeze(0)
        attn = self.softmax(attn + bias)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))


class SwinBlock3D(nn.Module):
    """
    One Swin Transformer block for 3D volumes.
    Uses regular (shift=0) windows followed by shifted (shift=ws//2) windows.
    Applied at the bottleneck where spatial dims are small enough to be cheap.
    """
    def __init__(self, dim, window_size=4, num_heads=4, mlp_ratio=2., drop=0.):
        super().__init__()
        self.ws = window_size
        self.norm1_reg  = nn.LayerNorm(dim)
        self.norm1_shift = nn.LayerNorm(dim)
        self.norm2_reg  = nn.LayerNorm(dim)
        self.norm2_shift = nn.LayerNorm(dim)

        self.attn_reg   = WindowAttention3D(dim, window_size, num_heads, attn_drop=drop, proj_drop=drop)
        self.attn_shift = WindowAttention3D(dim, window_size, num_heads, attn_drop=drop, proj_drop=drop)

        mlp_hidden = int(dim * mlp_ratio)
        self.mlp_reg = nn.Sequential(
            nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),  nn.Dropout(drop))
        self.mlp_shift = nn.Sequential(
            nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),  nn.Dropout(drop))

    def _pad_to_window(self, x):
        """Pad (B,C,D,H,W) so each dim is divisible by window_size."""
        B, C, D, H, W = x.shape
        ws = self.ws
        pd = (ws - D % ws) % ws
        ph = (ws - H % ws) % ws
        pw = (ws - W % ws) % ws
        if pd or ph or pw:
            x = F.pad(x, (0, pw, 0, ph, 0, pd))
        return x, (D, H, W)

    def _attn_pass(self, x, attn, norm, shift):
        B, C, D, H, W = x.shape
        ws = self.ws
        # optional cyclic shift
        if shift:
            s = ws // 2
            xs = torch.roll(x, shifts=(-s, -s, -s), dims=(2, 3, 4))
        else:
            xs = x
        # partition → flatten tokens
        wins = window_partition_3d(xs, ws)            # (nW*B, ws, ws, ws, C)
        nW = wins.shape[0] // B
        wins_flat = wins.view(-1, ws**3, C)           # (nW*B, ws³, C)
        # attention
        wins_flat = wins_flat + attn(norm(wins_flat))
        # reverse
        wins = wins_flat.view(-1, ws, ws, ws, C)
        xs = window_reverse_3d(wins, ws, D, H, W)
        # reverse shift
        if shift:
            xs = torch.roll(xs, shifts=(s, s, s), dims=(2, 3, 4))
        return xs

    def forward(self, x):
        # x: (B, C, D, H, W)
        x, orig = self._pad_to_window(x)
        B, C, D, H, W = x.shape

        # Regular windows
        shortcut = x
        x_seq = x.permute(0,2,3,4,1).reshape(B*D*H*W, C)   # token view for norm
        # We pass windows through attention; use _attn_pass for cleanliness
        x = self._attn_pass(x, self.attn_reg, self.norm1_reg, shift=False)
        # MLP on regular pass
        xp = x.permute(0,2,3,4,1)
        xp = xp + self.mlp_reg(self.norm2_reg(xp))
        x = xp.permute(0,4,1,2,3)

        # Shifted windows
        x = self._attn_pass(x, self.attn_shift, self.norm1_shift, shift=True)
        xp = x.permute(0,2,3,4,1)
        xp = xp + self.mlp_shift(self.norm2_shift(xp))
        x = xp.permute(0,4,1,2,3)

        # Crop back to original size
        x = x[:, :, :orig[0], :orig[1], :orig[2]]
        return x


# ─────────────────────────────────────────────
# Updated building blocks (CBAM3D instead of CAM)
# ─────────────────────────────────────────────

class ConvBlock3DMSFFCBAM(nn.Module):
    """MSFF residual block with CBAM3D attention (replaces original CAM version)."""
    def __init__(self, in_channels, out_channels, norm, force_skip=False, scale=1.):
        super().__init__()
        self.scale = scale
        self.conv1 = ConvBlock3DMSFF(in_channels, out_channels, norm, act_out=False)
        self.cbam  = CBAM3D(out_channels)
        self.shortcut = None
        if in_channels != out_channels or force_skip:
            self.shortcut = nn.Conv3d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        identity = x
        out = self.cbam(self.conv1(x))
        if self.shortcut is not None:
            identity = self.shortcut(identity)
        return F.leaky_relu(out + identity * self.scale, 0.2, inplace=True)


class ConvDownBlock3DMSFFCBAM(nn.Module):
    def __init__(self, in_channels, out_channels, norm, force_skip=False, scale=1.):
        super().__init__()
        self.pool      = nn.MaxPool3d(2, 2)
        self.res_block = ConvBlock3DMSFFCBAM(in_channels, out_channels, norm, force_skip, scale)

    def forward(self, x):
        return self.res_block(self.pool(x))


class ConvUpBlock3DMSFFCBAM(nn.Module):
    def __init__(self, in_channels, out_channels, norm, force_skip=False, scale=1.):
        super().__init__()
        self.up_transpose = nn.ConvTranspose3d(in_channels, out_channels, 2, 2)
        self.res_block    = ConvBlock3DMSFFCBAM(out_channels*2, out_channels, norm, force_skip, scale)

    def forward(self, x, skip):
        x = self.up_transpose(x)
        # Align spatial dims in case of odd-sized inputs (same fix as original pix2pix)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
        return self.res_block(torch.cat([x, skip], dim=1))


# ─────────────────────────────────────────────
# Improved UNet3DMSFF  (drop-in replacement)
# ─────────────────────────────────────────────

class UNet3DMSFF_Improved(nn.Module):
    """
    XOCT generator with two improvements:
      1. CBAM3D instead of CAM at every encoder/decoder block
         (spatial + channel attention for better vessel localisation)
      2. SwinBlock3D inserted at the bottleneck
         (long-range self-attention for cross-layer vascular dependencies)

    Interface is identical to the original UNet3DMSFF so it can be
    swapped in XOCT_model.py with a single import change.
    """
    def __init__(self, in_channels=1, out_channels=1, base_ch=32, max_ch=256,
                 norm='group', force_skip=False, add_scale=False,
                 swin_window_size=4, swin_heads=4, grad_checkpoint=False):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint

        # ── Encoder ────────────────────────────────────────────────
        self.stem_enc = ConvResidualBlock3D(in_channels, base_ch, 1, norm,
                                            force_skip=False, scale=1.)
        self.enc1  = ConvBlock3DMSFFCBAM(base_ch, base_ch, norm, force_skip, 1.)

        ch2 = min(base_ch*2,  max_ch)
        ch3 = min(base_ch*4,  max_ch)
        ch4 = min(base_ch*8,  max_ch)
        ch5 = min(base_ch*8,  max_ch)
        ch6 = min(base_ch*16, max_ch)

        sc = [1., 0.8, 0.6, 0.4, 0.2, 0.] if add_scale else [1.]*6

        self.down1 = ConvDownBlock3DMSFFCBAM(base_ch, ch2, norm, force_skip, sc[1])
        self.down2 = ConvDownBlock3DMSFFCBAM(ch2, ch3, norm, force_skip, sc[2])
        self.down3 = ConvDownBlock3DMSFFCBAM(ch3, ch4, norm, force_skip, sc[3])
        self.down4 = ConvDownBlock3DMSFFCBAM(ch4, ch5, norm, force_skip, sc[4])
        self.down5 = ConvDownBlock3DMSFFCBAM(ch5, ch6, norm, force_skip, sc[5])

        # ── Bottleneck: conv + Swin3D ───────────────────────────────
        self.bottleneck_conv = ConvBlock3DMSFFCBAM(ch6, ch6, norm, force_skip,
                                                    sc[5])
        # Swin block: long-range attention at the coarsest resolution
        # (ch6 channels, small spatial size after 5 down-samplings)
        self.bottleneck_swin = SwinBlock3D(dim=ch6,
                                           window_size=swin_window_size,
                                           num_heads=swin_heads)

        # ── Decoder ────────────────────────────────────────────────
        self.up5 = ConvUpBlock3DMSFFCBAM(ch6, ch5, norm, force_skip, sc[4])
        self.up4 = ConvUpBlock3DMSFFCBAM(ch5, ch4, norm, force_skip, sc[3])
        self.up3 = ConvUpBlock3DMSFFCBAM(ch4, ch3, norm, force_skip, sc[2])
        self.up2 = ConvUpBlock3DMSFFCBAM(ch3, ch2, norm, force_skip, sc[1])
        self.up1 = ConvUpBlock3DMSFFCBAM(ch2, base_ch, norm, force_skip, 1.)

        self.stem_dec = ConvResidualBlock3D(base_ch, base_ch, 1, norm,
                                            force_skip=False, scale=1.)
        self.out_conv = nn.Conv3d(base_ch, out_channels, 1)

    def weight_init(self, mean, std):
        for m in self._modules:
            _normal_init(self._modules[m], mean, std)

    def _run(self, module, *args):
        if self.grad_checkpoint and self.training:
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    def forward(self, x):
        stem = self.stem_enc(x)
        e1   = self.enc1(stem)
        e2   = self._run(self.down1, e1)
        e3   = self._run(self.down2, e2)
        e4   = self._run(self.down3, e3)
        e5   = self._run(self.down4, e4)
        e6   = self._run(self.down5, e5)

        # Bottleneck: conv attention → Swin long-range attention
        bn = self.bottleneck_conv(e6)
        bn = self._run(self.bottleneck_swin, bn)

        d5 = self._run(self.up5, bn, e5)
        d4 = self._run(self.up4, d5, e4)
        d3 = self._run(self.up3, d4, e3)
        d2 = self._run(self.up2, d3, e2)
        d1 = self._run(self.up1, d2, e1)

        out = torch.tanh(self.out_conv(self.stem_dec(d1)))
        return out, [d1]


def _normal_init(m, mean, std):
    if isinstance(m, (nn.ConvTranspose3d, nn.Conv3d)):
        m.weight.data.normal_(mean, std)
        if m.bias is not None:
            m.bias.data.zero_()


# ─────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────

if __name__ == '__main__':
    model = UNet3DMSFF_Improved(1, 1, base_ch=32, max_ch=256,
                                  norm='group', force_skip=True,
                                  add_scale=True,
                                  swin_window_size=3, swin_heads=4)
    total = sum(p.numel() for p in model.parameters())
    print(f'Total parameters: {total:,}')

    x = torch.rand(1, 1, 48, 48, 48)   # smaller size for CPU test
    out, decs = model(x)
    print(f'Output shape: {out.shape}')   # expect (1, 1, 48, 48, 48)
    print('Sanity check passed.')
