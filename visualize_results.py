"""
visualize_results.py
====================
Generates publication-quality figures and metrics for the IEEE report.

Results structure (from test3d_3M.py):
    results/xoct_improved_3M_50/test_latest/fake_B/
        10311.npy   (1, D, H, W) uint8  0-255

Usage (run after test3d_3M.py):
    python visualize_results.py \
        --name         xoct_improved_3M_50 \
        --results_dir  ./results \
        --gt_dir       ./octa-500/OCT2OCTA3M_3D/B \
        --oct_dir      ./octa-500/OCT2OCTA3M_3D/A \
        --seg_dir      ./octa-500/Label/GT_Layers_npy \
        --loss_log     ./checkpoints/xoct_improved_3M_50/loss_log.txt \
        --split_csv    ./octa-500/OCT2OCTA3M_3D/datasplit/xoct/test_pids.csv \
        --output_dir   ./results/figures
"""

import os, csv, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_vol(path):
    """Load .npy, squeeze to (D,H,W), return float32 0-255."""
    v = np.load(str(path)).astype(np.float32)
    while v.ndim > 3:
        v = v.squeeze(0)
    return v

def norm01(v):
    mn, mx = v.min(), v.max()
    return (v - mn) / (mx - mn + 1e-8)

def best_slice(v):
    return int(np.argmax([v[i].var() for i in range(v.shape[0])]))

def enface(vol, seg, label):
    mask = (seg == label).astype(np.float32)
    return (vol * mask).sum(0) / (mask.sum(0) + 1e-6)

def metrics(pred, gt):
    p, g = norm01(pred), norm01(gt)
    s = ssim(g, p, data_range=1.0)
    ps = psnr(g, p, data_range=1.0)
    m = float(np.mean(np.abs(p - g)))
    return s, ps, m

def parse_loss_log(path):
    losses = {}
    if not Path(path).exists():
        return losses
    with open(path) as f:
        for line in f:
            if 'epoch' not in line:
                continue
            try:
                parts = line.split(')')[1].strip().split()
                for i in range(0, len(parts)-1, 2):
                    k = parts[i].rstrip(':')
                    losses.setdefault(k, []).append(float(parts[i+1]))
            except Exception:
                continue
    return losses


# ── Figure 1: Comparison Grid ─────────────────────────────────────────────────

def fig_comparison(pids, pred_dir, gt_dir, oct_dir, out, n=6):
    pids = pids[:n]
    fig, axes = plt.subplots(len(pids), 4, figsize=(16, 4*len(pids)))
    fig.patch.set_facecolor('#0f0f0f')
    if len(pids) == 1:
        axes = axes[None]

    for col, title in enumerate(['Input OCT','Predicted OCTA','Ground Truth OCTA','Difference Map']):
        axes[0, col].set_title(title, color='white', fontsize=12, fontweight='bold', pad=8)

    for row, pid in enumerate(pids):
        oct_v  = norm01(load_vol(Path(oct_dir)  / f"{pid}.npy"))
        gt_v   = norm01(load_vol(Path(gt_dir)   / f"{pid}.npy"))
        p_path = Path(pred_dir) / f"{pid}.npy"
        pred_v = norm01(load_vol(p_path)) if p_path.exists() else None

        sl = best_slice(gt_v)
        imgs  = [oct_v[sl], pred_v[sl] if pred_v is not None else np.zeros_like(gt_v[sl]),
                 gt_v[sl],  np.abs((pred_v[sl] if pred_v is not None else gt_v[sl]) - gt_v[sl])]
        cmaps = ['gray','gray','gray','hot']

        for col, (img, cm) in enumerate(zip(imgs, cmaps)):
            ax = axes[row, col]
            ax.imshow(img, cmap=cm, vmin=0, vmax=1)
            ax.set_ylabel(f'ID {pid}', color='white', fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor('#0f0f0f')
            for sp in ax.spines.values(): sp.set_edgecolor('#333')

    plt.suptitle('XOCT Improved — OCT → OCTA Translation', color='white',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0f0f0f')
    plt.close()
    print(f"  Saved: {out}")


# ── Figure 2: Layer Projections ───────────────────────────────────────────────

def fig_projections(pids, pred_dir, gt_dir, seg_dir, out, n=4):
    pids = [p for p in pids[:n]
            if (Path(pred_dir)/f"{p}.npy").exists() and
               (Path(seg_dir) /f"{p}.npy").exists()]
    if not pids:
        print("  SKIP layer projections: no matched files")
        return

    fig, axes = plt.subplots(len(pids), 4, figsize=(16, 4*len(pids)))
    fig.patch.set_facecolor('#0f0f0f')
    if len(pids) == 1:
        axes = axes[None]

    for col, title in enumerate(['Pred ILM-OPL','GT ILM-OPL','Pred OPL-BM','GT OPL-BM']):
        axes[0, col].set_title(title, color='white', fontsize=11, fontweight='bold', pad=8)

    for row, pid in enumerate(pids):
        gt_v   = norm01(load_vol(Path(gt_dir)   / f"{pid}.npy"))
        pred_v = norm01(load_vol(Path(pred_dir) / f"{pid}.npy"))
        seg    = load_vol(Path(seg_dir) / f"{pid}.npy")

        projs = [enface(pred_v, seg, 1), enface(gt_v, seg, 1),
                 enface(pred_v, seg, 2), enface(gt_v, seg, 2)]

        for col, proj in enumerate(projs):
            ax = axes[row, col]
            ax.imshow(norm01(proj), cmap='gray', vmin=0, vmax=1)
            ax.set_ylabel(f'ID {pid}', color='white', fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor('#0f0f0f')
            for sp in ax.spines.values(): sp.set_edgecolor('#333')

    plt.suptitle('XOCT Improved — Layer-Specific En-Face Projections',
                 color='white', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0f0f0f')
    plt.close()
    print(f"  Saved: {out}")


# ── Figure 3: Metrics Bar Chart ───────────────────────────────────────────────

def fig_metrics(data, out):
    pids  = [d['pid']  for d in data]
    ssims = [d['ssim'] for d in data]
    psnrs = [d['psnr'] for d in data]
    maes  = [d['mae']  for d in data]
    x = np.arange(len(pids))

    fig, axes = plt.subplots(3, 1, figsize=(max(12, len(pids)*0.7), 12))
    fig.patch.set_facecolor('#0f0f0f')

    for ax, vals, label, color in zip(
        axes,
        [ssims, psnrs, maes],
        ['SSIM ↑', 'PSNR (dB) ↑', 'MAE ↓'],
        ['#4FC3F7', '#81C784', '#FF8A65']
    ):
        ax.set_facecolor('#1a1a1a')
        ax.bar(x, vals, color=color, alpha=0.85)
        ax.axhline(np.mean(vals), color='white', linestyle='--', linewidth=1.2,
                   label=f'Mean: {np.mean(vals):.4f}')
        ax.set_ylabel(label, color='white', fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(pids, rotation=45, ha='right', color='white', fontsize=8)
        ax.tick_params(colors='white')
        ax.legend(facecolor='#2a2a2a', labelcolor='white', fontsize=10)
        for sp in ax.spines.values(): sp.set_edgecolor('#333')

    plt.suptitle('XOCT Improved — Per-Patient Metrics (Test Set)',
                 color='white', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0f0f0f')
    plt.close()
    print(f"  Saved: {out}")


# ── Figure 4: Loss Curves ─────────────────────────────────────────────────────

def fig_losses(log_path, out):
    losses = parse_loss_log(log_path)
    if not losses:
        print(f"  SKIP loss curves: {log_path} not found")
        return

    g_keys = [k for k in losses if k.startswith('G_')]
    d_keys = [k for k in losses if k.startswith('D_')]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.patch.set_facecolor('#0f0f0f')

    for ax, keys, cmap_name, title in [
        (axes[0], g_keys, 'Blues',   'Generator Losses'),
        (axes[1], d_keys, 'Oranges', 'Discriminator Losses'),
    ]:
        ax.set_facecolor('#1a1a1a')
        colors = plt.get_cmap(cmap_name)(np.linspace(0.4, 0.9, max(len(keys), 1)))
        for key, color in zip(keys, colors):
            vals = losses[key]
            w = max(1, min(20, len(vals)//4))
            smoothed = np.convolve(vals, np.ones(w)/w, mode='valid')
            ax.plot(smoothed, label=key, color=color, linewidth=1.5)
        ax.set_title(title, color='white', fontsize=12, fontweight='bold')
        ax.set_xlabel('Iterations', color='white')
        ax.set_ylabel('Loss',       color='white')
        ax.tick_params(colors='white')
        ax.legend(facecolor='#2a2a2a', labelcolor='white', fontsize=9, ncol=2)
        for sp in ax.spines.values(): sp.set_edgecolor('#333')

    plt.suptitle('XOCT Improved — Training Loss Curves',
                 color='white', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0f0f0f')
    plt.close()
    print(f"  Saved: {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name",       default="xoct_improved_3M_50")
    parser.add_argument("--results_dir",default="./results")
    parser.add_argument("--gt_dir",     default="./octa-500/OCT2OCTA3M_3D/B")
    parser.add_argument("--oct_dir",    default="./octa-500/OCT2OCTA3M_3D/A")
    parser.add_argument("--seg_dir",    default="./octa-500/Label/GT_Layers_npy")
    parser.add_argument("--loss_log",   default=None)
    parser.add_argument("--split_csv",  default="./octa-500/OCT2OCTA3M_3D/datasplit/xoct/test_pids.csv")
    parser.add_argument("--output_dir", default="./results/figures")
    parser.add_argument("--epoch",      default="latest")
    parser.add_argument("--n_compare",  type=int, default=6)
    args = parser.parse_args()

    # Predicted volumes location
    pred_dir = Path(args.results_dir) / args.name / f"test_{args.epoch}" / "fake_B"
    out      = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    loss_log = args.loss_log or f"./checkpoints/{args.name}/loss_log.txt"

    print(f"Predicted results dir : {pred_dir}")
    print(f"Ground truth dir      : {args.gt_dir}")
    print(f"Output figures dir    : {out}")

    # Load test PIDs
    with open(args.split_csv) as f:
        pids = [r[0].strip() for r in csv.reader(f) if r[0].strip().isdigit()]
    print(f"Test patients: {len(pids)}\n")

    # Compute metrics
    print("Computing metrics...")
    metrics_data = []
    for pid in pids:
        gt_p   = Path(args.gt_dir) / f"{pid}.npy"
        pred_p = pred_dir          / f"{pid}.npy"
        if not (gt_p.exists() and pred_p.exists()):
            print(f"  SKIP {pid}: missing file(s)")
            continue
        s, ps, m = metrics(load_vol(pred_p), load_vol(gt_p))
        metrics_data.append({'pid': pid, 'ssim': s, 'psnr': ps, 'mae': m})
        print(f"  {pid}  SSIM={s:.4f}  PSNR={ps:.2f}dB  MAE={m:.4f}")

    # Print summary
    if metrics_data:
        ssims = [d['ssim'] for d in metrics_data]
        psnrs = [d['psnr'] for d in metrics_data]
        maes  = [d['mae']  for d in metrics_data]
        print(f"\n{'='*50}")
        print(f"  RESULTS ({len(metrics_data)} patients)")
        print(f"  SSIM : {np.mean(ssims):.4f} ± {np.std(ssims):.4f}")
        print(f"  PSNR : {np.mean(psnrs):.4f} ± {np.std(psnrs):.4f} dB")
        print(f"  MAE  : {np.mean(maes):.4f}  ± {np.std(maes):.4f}")
        print(f"{'='*50}\n")

        # Save CSV
        csv_path = out / "metrics_table.csv"
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['pid','ssim','psnr','mae'])
            w.writeheader(); w.writerows(metrics_data)
        print(f"  Saved: {csv_path}")

    # Generate figures
    print("\nGenerating figures...")
    matched_pids = [d['pid'] for d in metrics_data]

    if matched_pids:
        fig_comparison(matched_pids, pred_dir, args.gt_dir, args.oct_dir,
                       out/"comparison_grid.png", args.n_compare)
        fig_projections(matched_pids, pred_dir, args.gt_dir, args.seg_dir,
                        out/"layer_projections.png")
        fig_metrics(metrics_data, out/"metrics_summary.png")

    fig_losses(loss_log, out/"loss_curves.png")

    print(f"\nAll outputs saved to: {out.resolve()}")
    print("Ready for your IEEE report!")

if __name__ == "__main__":
    main()
