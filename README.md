# XOCT: Improving Retinal Vascular Reconstruction in OCT-to-OCTA Translation via Attention-Guided Feature Learning

**XOCT** is a deep learning framework for **OCT → OCTA translation** that integrates **Cross-Dimensional Supervision (CDS)** and a **Multi-Scale Feature Fusion (MSFF)** architecture to improve retinal vascular reconstruction. It introduces **layer-aware guidance** and **multi-scale contextual fusion**, enabling sharper vessel delineation and better preservation of fine microvascular structures across heterogeneous retinal layers.

**Original Key Highlights**
- **Cross-Dimensional Supervision (CDS)** — leverages segmentation-weighted en-face projections to enforce layer-specific learning and structural coherence.
- **Multi-Scale Feature Fusion (MSFF)** — captures vessel details across scales using isotropic, anisotropic, and large-kernel convolutions with adaptive channel reweighting.
- Demonstrated **state-of-the-art performance** on the [OCTA-500 dataset](https://ieee-dataport.org/open-access/octa-500), outperforming 2D, projection-based, and volumetric baselines.

---

### 1. CBAM3D — Spatial + Channel Attention

**File:** `models/msff3d_generator_improved.py`

The original XOCT uses a **Channel Attention Module (CAM)** inside every MSFF block, which rescales feature maps based on global average pooling across all spatial positions. While this helps select *which* feature channels matter, it ignores *where* in the 3D volume the relevant structures are located.

This fork replaces CAM with **CBAM3D** (Convolutional Block Attention Module, 3D), which applies attention sequentially:

```
Input → Channel Attention (avg + max pooling → SE-style gate)
      → Spatial Attention  (channel-avg + channel-max → 7×7×7 conv gate)
      → Output
```

The spatial branch generates a `(1, D, H, W)` weight map that suppresses background noise and amplifies vessel-rich regions — directly addressing the difficulty of reconstructing dense microvascular details.

**What changed:** `CAM` → `CBAM3D` in `ConvBlock3DMSFFCBAM`, used in all encoder and decoder blocks.

---

### 2. Swin Bottleneck — Long-Range 3D Attention

**File:** `models/msff3d_generator_improved.py`

Convolutions, even with the 5-branch MSFF structure, have a fixed local receptive field. Retinal vessels span multiple layers and can have long-range structural dependencies (e.g., the foveal avascular zone affects surrounding capillaries). Standard 3D convolutions cannot model these at the bottleneck without an extremely deep network.

This fork inserts a **SwinBlock3D** at the bottleneck, after the convolutional bottleneck block:

```
Bottleneck input
  → ConvBlock3DMSFFCBAM  (local MSFF + CBAM attention)
  → SwinBlock3D          (window-based self-attention, regular + shifted windows)
  → Decoder
```

The Swin block uses **non-overlapping 3D windows** of size `ws³` for self-attention, then **shifted windows** for cross-window communication — giving global context at O(N·ws³) instead of O(N²) cost. At the bottleneck, spatial dims are small (≈3–6 voxels per axis after 5 down-samplings on a 96-crop), making this computationally cheap.

**Two new training flags:**
```bash
--swin_window_size 4    # window size for bottleneck attention (default: 4)
--swin_heads 4          # number of attention heads (default: 4)
```

**No external dependencies required** — the Swin block is implemented in pure PyTorch with no `timm` dependency.

---

## 📁 Repository Structure

```
├── data/                          
├── models/
│   ├── msff3d_generator.py        
│   ├── msff3d_generator_improved.py  
│   ├── XOCT_model.py              
│   ├── XOCT_improved_model.py     
│   ├── hybrid_generator.py        
│   ├── networks3d.py              
│   └── networks.py                
├── options/                       
├── scripts_3M/                    
│   └── xoct/
│       ├── train.sh               
│       ├── train_improved.sh      
│       ├── test.sh
│       └── eval.sh
├── scripts_6M/                    
├── unet/                          
├── util/                          
└── README.md
```

---

## 📊 Dataset

The model is trained and evaluated on the **[OCTA-500 dataset](https://ieee-dataport.org/open-access/octa-500)**, which includes paired OCT/OCTA volumes and retinal layer segmentation annotations (3 mm × 3 mm and 6 mm × 6 mm subsets).

**Download steps:**
1. Register a free account at [IEEE DataPort](https://ieee-dataport.org)
2. Download `OCT2OCTA3M_3D` and `OCT2OCTA6M_3D`
3. Place them inside the repo as follows:

```
XOCT/
└── octa-500/
    ├── OCT2OCTA3M_3D/
    │   ├── train/
    │   └── test/
    └── OCT2OCTA6M_3D/
        ├── train/
        └── test/
```

---

## ⚙️ Environment Setup

### Option A — Mac (no conda, local testing)

```bash
cd XOCT
python3 -m venv xoct_env
source xoct_env/bin/activate

# PyTorch — CPU build works on Mac; MPS (Apple Silicon) is used automatically
pip install torch torchvision torchaudio

# Remaining dependencies
pip install einops nibabel scikit-image scipy matplotlib pandas tqdm \
            torchio imageio opencv-python h5py natsort dominate torchsummary
```

> **Apple Silicon (M1/M2/M3/M4):** MPS acceleration is activated automatically by PyTorch when CUDA is unavailable. No code changes needed — just leave `--gpu_ids ''` in the train command.

### Option B — Windows PC with NVIDIA GPU

Open PowerShell or CMD:

```powershell
# Check your CUDA version first
nvidia-smi

# Install PyTorch with CUDA 12.x support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Remaining dependencies
pip install einops nibabel scikit-image scipy matplotlib pandas tqdm `
            torchio imageio opencv-python h5py natsort dominate torchsummary
```

Verify your GPU is visible before training:

```python
import torch
print(torch.cuda.is_available())       # should print True
print(torch.cuda.get_device_name(0))   # should print your GPU name
```

### Option C — conda (remote GPU server / Linux)

```bash
conda create -n xoct python=3.11
conda activate xoct
pip install -r requirements.txt
```

---

## 🚀 Training

### Baseline (original XOCT)

```bash
bash scripts_3M/xoct/train.sh
```

### Improved model — Mac (local test)

Use a smaller crop and reduced channels so it fits in Mac RAM. This is for verifying the pipeline runs correctly, not for producing final results.

```bash
python train3d.py \
    --dataroot ./octa-500/OCT2OCTA3M_3D \
    --name xoct_improved_mac_test \
    --model XOCT_improved \
    --add_scale \
    --direction AtoB \
    --base_ch_g 32 \
    --max_ch_g 256 \
    --lambda_L1_3D 10 \
    --lambda_L1_2D 10 \
    --lambda_Perceptual_2D 1 \
    --dataset_mode alignedoct2octaall \
    --preprocess crop \
    --norm group \
    --pool_size 0 \
    --crop_size 48 \
    --batch_size 1 \
    --input_nc 1 \
    --output_nc 1 \
    --swin_window_size 3 \
    --swin_heads 4 \
    --no_flip \
    --gpu_ids ''
```

### Improved model — Windows NVIDIA GPU (full training)

```bash
python train3d.py \
    --dataroot ./octa-500/OCT2OCTA3M_3D \
    --name xoct_improved_3M \
    --model XOCT_improved \
    --add_scale \
    --direction AtoB \
    --base_ch_g 64 \
    --max_ch_g 512 \
    --lambda_L1_3D 10 \
    --lambda_L1_2D 10 \
    --lambda_Perceptual_2D 1 \
    --dataset_mode alignedoct2octaall \
    --preprocess crop \
    --norm group \
    --pool_size 0 \
    --crop_size 96 \
    --batch_size 1 \
    --input_nc 1 \
    --output_nc 1 \
    --swin_window_size 4 \
    --swin_heads 4 \
    --gpu_ids 0 \
    --no_flip \
    --save_epoch_freq 50
```

**Key differences between Mac and GPU runs:**

| Flag | Mac (local test) | Windows NVIDIA (full train) |
|---|---|---|
| `--gpu_ids` | `''` | `0` |
| `--crop_size` | `48` | `96` |
| `--base_ch_g` | `32` | `64` |
| `--max_ch_g` | `256` | `512` |
| `--swin_window_size` | `3` | `4` |
| Backend | MPS (auto) | CUDA |

The code itself does not change between platforms — only the flags differ.

---

## 🧪 Testing and Evaluation

```bash
# Test
bash scripts_3M/xoct/test.sh

# Evaluate
bash scripts_3M/xoct/eval.sh
```
---
