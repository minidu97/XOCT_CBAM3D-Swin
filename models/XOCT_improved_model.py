# ============================================================
# XOCT Improved Model  (XOCT_model_improved.py)
#
# Identical to the original XOCT_model.py with one change:
#   UNet3DMSFF  →  UNet3DMSFF_Improved
#
# To use: pass --model XOCT_improved in your train script.
# Everything else (discriminators, losses, CDS projections)
# stays exactly the same.
# ============================================================

import torch
from collections import OrderedDict
import util.util3d as util
from util.image_pool import ImagePool
from .base_model import BaseModel
from . import networks3d
from . import networks_2g_st
from . import networks
from models.hybrid_generator import UNet3D2DAll
from models.msff3d_generator_improved import UNet3DMSFF_Improved   # <-- only change
from eval3d import cal_SSIM


class XoctImprovedModel(BaseModel):

    @staticmethod
    def modify_commandline_options(parser, isTrain):
        parser.add_argument('--add_scale',   action='store_true')
        parser.add_argument('--base_ch_g',   default=64,  type=int)
        parser.add_argument('--max_ch_g',    default=512, type=int)
        parser.add_argument('--lambda_L1_3D',          default=10, type=float)
        parser.add_argument('--lambda_L1_2D',          default=10, type=float)
        parser.add_argument('--lambda_Perceptual_2D',  default=0,  type=float)
        # New args for the Swin bottleneck
        parser.add_argument('--swin_window_size', default=4, type=int,
                            help='Window size for Swin bottleneck attention')
        parser.add_argument('--swin_heads',       default=4, type=int,
                            help='Number of attention heads in Swin bottleneck')
        parser.set_defaults(depth_size=128, grad_checkpoint=True)
        return parser

    def name(self):
        return 'XoctImprovedModel'

    def __init__(self, opt):
        BaseModel.__init__(self, opt)
        self.isTrain = opt.isTrain

        # ── Generator (improved) ────────────────────────────────────
        gen3d = UNet3DMSFF_Improved(
            in_channels=1, out_channels=1,
            base_ch=opt.base_ch_g, max_ch=opt.max_ch_g,
            norm=opt.norm, force_skip=True, add_scale=opt.add_scale,
            swin_window_size=getattr(opt, 'swin_window_size', 4),
            swin_heads=getattr(opt, 'swin_heads', 4),
            grad_checkpoint=getattr(opt, 'grad_checkpoint', False),
        )
        self.netG = UNet3D2DAll(gen3d, base_ch=opt.base_ch_g, norm=opt.norm)
        self.netG.weight_init(mean=0.0, std=0.02)
        self.netG.to(device=self.device)

        # ── Discriminators (unchanged) ──────────────────────────────
        if self.isTrain:
            use_sigmoid = opt.no_lsgan
            self.netD_3d = networks3d.define_D(
                opt.input_nc + opt.output_nc, opt.ndf,
                opt.netD, opt.n_layers_D, opt.norm,
                opt.init_type, opt.init_gain, self.gpu_ids, use_sigmoid)
            self.netD_ilm_opl = networks.define_D(
                opt.input_nc + opt.output_nc, opt.ndf, opt.netD,
                opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)
            self.netD_opl_bm = networks.define_D(
                opt.input_nc + opt.output_nc, opt.ndf, opt.netD,
                opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)
            self.netD_other = networks.define_D(
                opt.input_nc + opt.output_nc, opt.ndf, opt.netD,
                opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)

        if not self.isTrain or opt.continue_train:
            self.load_network(self.netG, 'G', opt.which_epoch)
            if self.isTrain:
                self.load_network(self.netD_3d, 'D_3d', opt.which_epoch)
                self.load_network(self.netD_ilm_opl, 'D_ilm_opl', opt.which_epoch)
                self.load_network(self.netD_opl_bm, 'D_opl_bm', opt.which_epoch)
                self.load_network(self.netD_other, 'D_other', opt.which_epoch)

        if self.isTrain:
            self.fake_AB_pool = ImagePool(opt.pool_size)
            self.criterionGAN = networks_2g_st.GANLoss(
                use_lsgan=not opt.no_lsgan).to(self.device)
            self.criterionL1 = torch.nn.L1Loss()
            self.criterionPerceptual = networks_2g_st.VGGPerceptualLoss(
                layers=["relu3_3"], requires_grad=False).to(self.device)

            self.optimizer_G = torch.optim.Adam(
                self.netG.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam([
                {'params': self.netD_3d.parameters(),      'lr': opt.lr, 'betas': (opt.beta1, 0.999)},
                {'params': self.netD_ilm_opl.parameters(), 'lr': opt.lr, 'betas': (opt.beta1, 0.999)},
                {'params': self.netD_opl_bm.parameters(),  'lr': opt.lr, 'betas': (opt.beta1, 0.999)},
                {'params': self.netD_other.parameters(),   'lr': opt.lr, 'betas': (opt.beta1, 0.999)},
            ])
            self.optimizers += [self.optimizer_G, self.optimizer_D]

        print('---------- Networks initialised (XOCT Improved) -------------')
        networks3d.print_network(self.netG)
        print('-----------------------------------------------')

    # ── All methods below are verbatim from original XOCT_model.py ──

    def set_input(self, input):
        AtoB = self.opt.direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device, dtype=torch.float)
        self.real_B = input['B' if AtoB else 'A'].to(self.device, dtype=torch.float)
        self.seg    = input['seg'].to(self.device, dtype=torch.float)

        self.real_A_ilm_opl = torch.sum(self.real_A * self.seg[:, 1:2], dim=2) / (torch.sum(self.seg[:, 1:2], dim=2) + 1e-6)
        self.real_B_ilm_opl = torch.sum(self.real_B * self.seg[:, 1:2], dim=2) / (torch.sum(self.seg[:, 1:2], dim=2) + 1e-6)
        self.real_A_opl_bm  = torch.sum(self.real_A * self.seg[:, 2:3], dim=2) / (torch.sum(self.seg[:, 2:3], dim=2) + 1e-6)
        self.real_B_opl_bm  = torch.sum(self.real_B * self.seg[:, 2:3], dim=2) / (torch.sum(self.seg[:, 2:3], dim=2) + 1e-6)
        self.real_A_other   = torch.sum(self.real_A * self.seg[:, 0:1], dim=2) / (torch.sum(self.seg[:, 0:1], dim=2) + 1e-6)
        self.real_B_other   = torch.sum(self.real_B * self.seg[:, 0:1], dim=2) / (torch.sum(self.seg[:, 0:1], dim=2) + 1e-6)

    def forward(self):
        self.fake_B, _, _, _, \
        self.fake_B_3d2d_ilm_opl, self.fake_B_3d2d_opl_bm, self.fake_B_3d2d_other, \
        _, _, _ = self.netG.forward(self.real_A, self.seg)

    def test(self):
        with torch.no_grad():
            self.fake_B, self.fake_B_feature_ilm_opl, self.fake_B_feature_opl_bm, \
            self.fake_B_feature_other, self.fake_B_3d2d_ilm_opl, \
            self.fake_B_3d2d_opl_bm, self.fake_B_3d2d_other, _, _, _ = \
                self.netG.forward(self.real_A, self.seg)

            self.ssim_ilm_opl = cal_SSIM(self.real_B_ilm_opl[0][0].cpu().numpy(),
                                          self.fake_B_3d2d_ilm_opl[0][0].cpu().numpy(), norm=True)
            self.ssim_opl_bm  = cal_SSIM(self.real_B_opl_bm[0][0].cpu().numpy(),
                                          self.fake_B_3d2d_opl_bm[0][0].cpu().numpy(), norm=True)
            self.ssim_mean    = cal_SSIM(self.real_B[0][0].mean(dim=0).cpu().numpy(),
                                          self.fake_B[0][0].mean(dim=0).cpu().numpy(), norm=True)
            self.ssim = (self.ssim_ilm_opl + self.ssim_opl_bm + self.ssim_mean) / 3

    def backward_D(self):
        fake_AB = self.fake_AB_pool.query(torch.cat((self.real_A, self.fake_B), 1))
        self.pred_fake = self.netD_3d.forward(fake_AB.detach())
        self.loss_D_fake = self.criterionGAN(self.pred_fake, False)

        fake_AB_ilm_opl = self.fake_AB_pool.query(torch.cat((self.real_A_ilm_opl, self.fake_B_3d2d_ilm_opl), 1))
        self.pred_fake_ilm_opl = self.netD_ilm_opl.forward(fake_AB_ilm_opl.detach())
        self.loss_D_fake_3d2d_ilm_opl = self.criterionGAN(self.pred_fake_ilm_opl, False)

        fake_AB_opl_bm = self.fake_AB_pool.query(torch.cat((self.real_A_opl_bm, self.fake_B_3d2d_opl_bm), 1))
        self.pred_fake_opl_bm = self.netD_opl_bm.forward(fake_AB_opl_bm.detach())
        self.loss_D_fake_3d2d_opl_bm = self.criterionGAN(self.pred_fake_opl_bm, False)

        fake_AB_other = self.fake_AB_pool.query(torch.cat((self.real_A_other, self.fake_B_3d2d_other), 1))
        self.pred_fake_other = self.netD_other.forward(fake_AB_other.detach())
        self.loss_D_fake_3d2d_other = self.criterionGAN(self.pred_fake_other, False)

        real_AB = torch.cat((self.real_A, self.real_B), 1)
        self.pred_real = self.netD_3d.forward(real_AB)
        self.loss_D_real = self.criterionGAN(self.pred_real, True)

        real_AB_ilm_opl = torch.cat((self.real_A_ilm_opl, self.real_B_ilm_opl), 1)
        self.pred_real_ilm_opl = self.netD_ilm_opl.forward(real_AB_ilm_opl)
        self.loss_D_real_ilm_opl = self.criterionGAN(self.pred_real_ilm_opl, True)

        real_AB_opl_bm = torch.cat((self.real_A_opl_bm, self.real_B_opl_bm), 1)
        self.pred_real_opl_bm = self.netD_opl_bm.forward(real_AB_opl_bm)
        self.loss_D_real_opl_bm = self.criterionGAN(self.pred_real_opl_bm, True)

        real_AB_other = torch.cat((self.real_A_other, self.real_B_other), 1)
        self.pred_real_other = self.netD_other.forward(real_AB_other)
        self.loss_D_real_other = self.criterionGAN(self.pred_real_other, True)

        self.loss_D = (self.loss_D_fake + self.loss_D_fake_3d2d_ilm_opl +
                       self.loss_D_fake_3d2d_opl_bm + self.loss_D_fake_3d2d_other +
                       self.loss_D_real + self.loss_D_real_ilm_opl +
                       self.loss_D_real_opl_bm + self.loss_D_real_other) * 0.5

    def backward_G(self):
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)
        self.loss_G_GAN = self.criterionGAN(self.netD_3d.forward(fake_AB), True)

        fake_AB_ilm_opl = torch.cat((self.real_A_ilm_opl, self.fake_B_3d2d_ilm_opl), 1)
        self.loss_G_GAN_3d2d_ilm_opl = self.criterionGAN(self.netD_ilm_opl.forward(fake_AB_ilm_opl), True)

        fake_AB_opl_bm = torch.cat((self.real_A_opl_bm, self.fake_B_3d2d_opl_bm), 1)
        self.loss_G_GAN_3d2d_opl_bm = self.criterionGAN(self.netD_opl_bm.forward(fake_AB_opl_bm), True)

        fake_AB_other = torch.cat((self.real_A_other, self.fake_B_3d2d_other), 1)
        self.loss_G_GAN_3d2d_other = self.criterionGAN(self.netD_other.forward(fake_AB_other), True)

        self.loss_G_L1               = self.criterionL1(self.fake_B, self.real_B) * self.opt.lambda_L1_3D
        self.loss_G_L1_3d2d_ilm_opl = self.criterionL1(self.fake_B_3d2d_ilm_opl, self.real_B_ilm_opl) * self.opt.lambda_L1_2D
        self.loss_G_L1_3d2d_opl_bm  = self.criterionL1(self.fake_B_3d2d_opl_bm,  self.real_B_opl_bm)  * self.opt.lambda_L1_2D
        self.loss_G_L1_3d2d_other   = self.criterionL1(self.fake_B_3d2d_other,   self.real_B_other)   * self.opt.lambda_L1_2D

        self.loss_G_Perceptual_3d2d_ilm_opl = self.criterionPerceptual.perceptual_loss(
            self.fake_B_3d2d_ilm_opl, self.real_B_ilm_opl) * self.opt.lambda_Perceptual_2D
        self.loss_G_Perceptual_3d2d_opl_bm  = self.criterionPerceptual.perceptual_loss(
            self.fake_B_3d2d_opl_bm,  self.real_B_opl_bm)  * self.opt.lambda_Perceptual_2D
        self.loss_G_Perceptual_3d2d_other   = self.criterionPerceptual.perceptual_loss(
            self.fake_B_3d2d_other,   self.real_B_other)   * self.opt.lambda_Perceptual_2D

        self.loss_G = (self.loss_G_GAN + self.loss_G_GAN_3d2d_ilm_opl +
                       self.loss_G_GAN_3d2d_opl_bm + self.loss_G_GAN_3d2d_other +
                       self.loss_G_L1 + self.loss_G_L1_3d2d_ilm_opl +
                       self.loss_G_L1_3d2d_opl_bm + self.loss_G_L1_3d2d_other +
                       self.loss_G_Perceptual_3d2d_ilm_opl +
                       self.loss_G_Perceptual_3d2d_opl_bm +
                       self.loss_G_Perceptual_3d2d_other)

    def _use_fp16(self):
        return bool(self.gpu_ids) and not getattr(self.opt, 'no_fp16', False)

    def optimize_parameters(self):
        use_fp16 = self._use_fp16()
        if not hasattr(self, 'scaler'):
            self.scaler = torch.amp.GradScaler('cuda', enabled=use_fp16)

        with torch.amp.autocast('cuda', enabled=use_fp16):
            self.forward()

        self.set_requires_grad(self.netD_3d, True)
        self.set_requires_grad(self.netD_ilm_opl, True)
        self.set_requires_grad(self.netD_opl_bm, True)
        self.optimizer_D.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=use_fp16):
            self.backward_D()
        if use_fp16:
            self.scaler.scale(self.loss_D).backward()
            self.scaler.step(self.optimizer_D)
        else:
            self.loss_D.backward()
            self.optimizer_D.step()

        if self.gpu_ids:
            torch.cuda.empty_cache()

        self.set_requires_grad(self.netD_3d, False)
        self.set_requires_grad(self.netD_ilm_opl, False)
        self.set_requires_grad(self.netD_opl_bm, False)
        self.optimizer_G.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=use_fp16):
            self.backward_G()
        if use_fp16:
            self.scaler.scale(self.loss_G).backward()
            self.scaler.step(self.optimizer_G)
            self.scaler.update()
        else:
            self.loss_G.backward()
            self.optimizer_G.step()

    def get_current_errors(self):
        return OrderedDict([
            ('G_GAN',                      self.loss_G_GAN.item()),
            ('G_GAN_3d2d_ilm_opl',         self.loss_G_GAN_3d2d_ilm_opl.item()),
            ('G_GAN_3d2d_opl_bm',          self.loss_G_GAN_3d2d_opl_bm.item()),
            ('G_GAN_3d2d_other',           self.loss_G_GAN_3d2d_other.item()),
            ('G_L1',                        self.loss_G_L1.item()),
            ('G_L1_3d2d_ilm_opl',          self.loss_G_L1_3d2d_ilm_opl.item()),
            ('G_L1_3d2d_opl_bm',           self.loss_G_L1_3d2d_opl_bm.item()),
            ('G_L1_3d2d_other',            self.loss_G_L1_3d2d_other.item()),
            ('G_Perceptual_3d2d_ilm_opl',  self.loss_G_Perceptual_3d2d_ilm_opl.item()),
            ('G_Perceptual_3d2d_opl_bm',   self.loss_G_Perceptual_3d2d_opl_bm.item()),
            ('G_Perceptual_3d2d_other',    self.loss_G_Perceptual_3d2d_other.item()),
            ('D_real',                      self.loss_D_real.item()),
            ('D_real_ilm_opl',             self.loss_D_real_ilm_opl.item()),
            ('D_real_opl_bm',              self.loss_D_real_opl_bm.item()),
            ('D_real_other',               self.loss_D_real_other.item()),
            ('D_fake',                      self.loss_D_fake.item()),
            ('D_fake_3d2d_ilm_opl',        self.loss_D_fake_3d2d_ilm_opl.item()),
            ('D_fake_3d2d_opl_bm',         self.loss_D_fake_3d2d_opl_bm.item()),
            ('D_fake_3d2d_other',          self.loss_D_fake_3d2d_other.item()),
        ])

    def save(self, label):
        self.save_network(self.netG,          'G',          label, self.gpu_ids)
        self.save_network(self.netD_3d,       'D_3d',       label, self.gpu_ids)
        self.save_network(self.netD_ilm_opl,  'D_ilm_opl',  label, self.gpu_ids)
        self.save_network(self.netD_opl_bm,   'D_opl_bm',   label, self.gpu_ids)
        self.save_network(self.netD_other,    'D_other',    label, self.gpu_ids)
