"""
prepare_dataset_v2.py
=====================
Converts raw OCTA-500 (3mm) BMP slices into the .npy format
that XOCT's alignedoct2octaall_dataset.py actually expects.

Expected output structure:
    octa-500/
    ├── OCT2OCTA3M_3D/
    │   ├── A/                  <- OCT volumes as .npy  (one per patient)
    │   ├── B/                  <- OCTA volumes as .npy (one per patient)
    │   └── datasplit/xoct/
    │       ├── train_pids.csv
    │       └── test_pids.csv
    └── Label/
        └── GT_Layers_npy/      <- seg label maps as .npy (one per patient)

Volume .npy shape  : (D, H, W)  e.g. (640, 304, 304)  uint8
Seg    .npy shape  : (1, D, H, W)  values 0/1/2        uint8
    0 = other (outside ILM-BM)
    1 = ILM -> OPL
    2 = OPL -> BM

Usage:
    python prepare_dataset_v2.py \
        --downloads /Users/miniduwickramaarachchi/Downloads \
        --output    /Users/miniduwickramaarachchi/Documents/PHD\ Studies\ /Sem\ 2/Medical\ Imaging/XOCT/octa-500 \
        --max_patients 50 \
        --train_ratio 0.8 \
        --seed 42
"""

import os, random, argparse
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm


# ── helpers ──────────────────────────────────────────────────────────────────

def load_bmp_volume(folder):
    """Load all BMP slices in a folder into a (D, H, W) uint8 array."""
    files = sorted(folder.glob("*.bmp"))
    if not files:
        return None
    slices = [np.array(Image.open(f).convert("L")) for f in files]
    return np.stack(slices, axis=0).astype(np.uint8)   # (D, H, W)


def mat_to_seg_label(mat_path, depth):
    """
    Convert GT_Layers .mat  ->  (1, D, H, W) uint8 label map.
    Values: 0=other, 1=ILM-OPL, 2=OPL-BM
    Layer indices: ILM=0, OPL=3, BM=5
    """
    import scipy.io as sio
    mat   = sio.loadmat(str(mat_path))
    layer = mat['Layer'].astype(np.int32)   # (6, H, W)
    _, H, W = layer.shape

    ilm = np.clip(layer[0], 0, depth - 1)
    opl = np.clip(layer[3], 0, depth - 1)
    bm  = np.clip(layer[5], 0, depth - 1)

    d_idx = np.arange(depth, dtype=np.int32)[:, None, None]   # (D,1,1)
    seg   = np.zeros((depth, H, W), dtype=np.uint8)
    seg[( d_idx >= ilm) & (d_idx <  opl)] = 1
    seg[( d_idx >= opl) & (d_idx <= bm )] = 2

    return seg[None]   # (1, D, H, W)


def find_oct_folder(pid, oct_dir_1, oct_dir_2):
    for d in [oct_dir_1, oct_dir_2]:
        p = d / pid
        if p.exists():
            return p
    return None


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads",     default=os.path.expanduser("~/Downloads"))
    parser.add_argument("--output",        default="./octa-500")
    parser.add_argument("--max_patients",  type=int,   default=50)
    parser.add_argument("--train_ratio",   type=float, default=0.8)
    parser.add_argument("--seed",          type=int,   default=42)
    args = parser.parse_args()

    downloads = Path(args.downloads)
    output    = Path(args.output)

    # Source paths
    oct_dir_1 = downloads / "OCTA_3mm"   / "OCT"
    oct_dir_2 = downloads / "OCTA_3mm 2" / "OCT"
    octa_dir  = downloads / "OCTA_3mm 3" / "OCTA"
    seg_dir   = downloads / "Label"       / "GT_Layers"

    # Output paths  (matching exactly what the dataloader expects)
    dir_A     = output / "OCT2OCTA3M_3D" / "A"
    dir_B     = output / "OCT2OCTA3M_3D" / "B"
    dir_seg   = output / "Label" / "GT_Layers_npy"
    split_dir = output / "OCT2OCTA3M_3D" / "datasplit" / "xoct"

    for d in [dir_A, dir_B, dir_seg, split_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Collect all valid 3M patient IDs (10301-10500)
    oct_ids  = {p.name for p in oct_dir_1.iterdir() if p.is_dir() and p.name.isdigit()}
    oct_ids |= {p.name for p in oct_dir_2.iterdir() if p.is_dir() and p.name.isdigit()}
    octa_ids = {p.name for p in octa_dir.iterdir()  if p.is_dir() and p.name.isdigit()}
    seg_ids  = {f.stem for f in seg_dir.glob("*.mat")
                if f.stem.isdigit() and 10301 <= int(f.stem) <= 10500}

    paired = sorted(oct_ids & octa_ids & seg_ids)
    print(f"Fully paired patients: {len(paired)}")

    # Random subset
    random.seed(args.seed)
    random.shuffle(paired)
    paired = paired[:args.max_patients]
    print(f"Using {len(paired)} patients (--max_patients {args.max_patients})")

    # Train / test split
    n_train   = int(len(paired) * args.train_ratio)
    train_ids = sorted(paired[:n_train])
    test_ids  = sorted(paired[n_train:])
    print(f"Train: {len(train_ids)}  |  Test: {len(test_ids)}\n")

    # Write CSVs
    for name, ids in [("train", train_ids), ("test", test_ids)]:
        with open(split_dir / f"{name}_pids.csv", "w") as f:
            f.write("pid\n")
            for pid in ids:
                f.write(f"{pid}\n")
    print("CSVs written.\n")

    # Process each patient
    all_ids = train_ids + test_ids
    skipped = []

    for pid in tqdm(all_ids, desc="Processing patients"):

        # ── OCT volume ───────────────────────────────────────────────
        oct_folder = find_oct_folder(pid, oct_dir_1, oct_dir_2)
        oct_out    = dir_A / f"{pid}.npy"
        if not oct_out.exists():
            vol = load_bmp_volume(oct_folder)
            if vol is None:
                skipped.append((pid, "no OCT BMPs"))
                continue
            np.save(str(oct_out), vol)

        # ── OCTA volume ──────────────────────────────────────────────
        octa_folder = octa_dir / pid
        octa_out    = dir_B / f"{pid}.npy"
        if not octa_out.exists():
            vol = load_bmp_volume(octa_folder)
            if vol is None:
                skipped.append((pid, "no OCTA BMPs"))
                continue
            np.save(str(octa_out), vol)

        # ── Segmentation label map ───────────────────────────────────
        seg_out = dir_seg / f"{pid}.npy"
        if not seg_out.exists():
            mat_path = seg_dir / f"{pid}.mat"
            # infer depth from OCT volume
            oct_vol  = np.load(str(oct_out))
            depth    = oct_vol.shape[0]
            try:
                seg = mat_to_seg_label(mat_path, depth)
                np.save(str(seg_out), seg)
            except Exception as e:
                skipped.append((pid, f"seg error: {e}"))
                continue

    print(f"\nDone! Skipped {len(skipped)} patients: {skipped}")
    print("\nFinal output:")
    print(f"  A/   : {len(list(dir_A.glob('*.npy')))} files")
    print(f"  B/   : {len(list(dir_B.glob('*.npy')))} files")
    print(f"  seg/ : {len(list(dir_seg.glob('*.npy')))} files")
    print(f"\nDataroot for training: {(output / 'OCT2OCTA3M_3D').resolve()}")


if __name__ == "__main__":
    main()