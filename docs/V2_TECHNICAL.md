# ChronoScribe V2 — Technical Documentation

## Executive Summary

**ChronoScribe V2** is an advanced deep learning system for **palimpsest layer separation** — the digital recovery of hidden text from overwritten historical manuscripts. The system leverages **multispectral imaging (MSI)** data and a custom **Attention U-Net** neural network architecture to computationally separate overlapping text layers that would otherwise be illegible to the human eye.

| Key Metric | Value |
|------------|-------|
| **Model Architecture** | Attention U-Net (31M parameters) |
| **Input Channels** | 39 spectral bands (365nm–1050nm) |
| **Output Channels** | 2 (Overtext + Undertext) |
| **Training Loss** | 0.004554 (MSE+L1+Edge combined) |
| **Processed Folios** | 36 of 44 available |
| **Processing Time** | ~18s per folio (1024×1024 px) |

---

## 1. Problem Statement

### 1.1 What is a Palimpsest?

A **palimpsest** is a manuscript where the original writing has been scraped off or washed away and the parchment reused for new text. This practice was common in medieval Europe when parchment was expensive. Famous examples include:

- **Archimedes Palimpsest** — recovered mathematical treatises
- **Codex Ephraemi Rescriptus** — biblical manuscripts
- **Dante Codex** — the subject of this implementation

### 1.2 The Challenge

Recovering the original (under)text is extremely difficult because:
1. **Overwriting**: The newer text physically overlaps the older text
2. **Degradation**: Chemical fading of the original ink over centuries
3. **Interference**: The visible (over)text obscures the hidden layer

### 1.3 Our Solution

ChronoScribe V2 uses **multispectral imaging** to capture the manuscript at 39 different wavelengths (ultraviolet to infrared). Different inks and parchment conditions respond differently across the spectrum. The neural network learns to exploit these spectral differences to computationally separate the text layers.

---

## 2. System Architecture

### 2.1 Pipeline Overview

```
┌─────────────────┐     ┌────────────────────┐     ┌─────────────────────┐     ┌──────────────────┐
│  MSI Capture    │ ──▶ │  Target Generation │ ──▶ │  Model Training     │ ──▶ │  Batch Inference │
│  (39 bands)     │     │  (PCA + Quotient)  │     │  (Attention U-Net)  │     │  (Layer Output)  │
└─────────────────┘     └────────────────────┘     └─────────────────────┘     └──────────────────┘
```

### 2.2 Data Flow

```mermaid
flowchart TB
    subgraph Input["Input Data"]
        MSI["Multispectral Images<br/>39 bands × 1024×1024"]
    end
    
    subgraph Targets["Target Generation"]
        PCA["PCA Analysis"]
        QUO["IR/Blue Quotient"]
        PC1["PC1 → Overtext Target"]
        QT["Quotient → Undertext Target"]
    end
    
    subgraph Model["Neural Network"]
        ENC["Encoder<br/>(Feature Extraction)"]
        ATT["Attention Gates<br/>(Focus on Text)"]
        DEC["Decoder<br/>(Reconstruction)"]
    end
    
    subgraph Output["Results"]
        OVR["Overtext Layer"]
        UND["Undertext Layer"]
    end
    
    MSI --> PCA --> PC1
    MSI --> QUO --> QT
    MSI --> ENC --> ATT --> DEC
    PC1 & QT -.-> |"Training"| DEC
    DEC --> OVR & UND
```

---

## 3. Technical Components

### 3.1 Input Data: Multispectral Imaging

**Source**: Dante Palimpsest dataset  
**Format**: TIFF images (16-bit grayscale)  
**Resolution**: ~7400×7400 pixels (downsampled to 1024×1024 for processing)

| Imaging Mode | Wavelength Range | Bands | Purpose |
|-------------|-----------------|-------|---------|
| Reflectance (M) | 365nm – 1050nm | 19 | Surface ink visibility |
| Fluorescence (W) | 365nm – 450nm (excitation) | 20 | Ink chemical response |

**Filename Convention**: `Dante_{folio}+{Mode}{Wavelength}{Modifier}_{Band}_F.tif`  
Example: `Dante_1r+M0365UV_001_F.tif` → Reflectance, 365nm, Band 001

### 3.2 Target Generation

Two complementary techniques generate training targets:

#### 3.2.1 PCA (Principal Component Analysis) → Overtext

```python
PC1 = PCA(n_components=3).fit_transform(MSI_cube)[:, 0]
```

- **Rationale**: PC1 captures the maximum variance, which corresponds to the dominant (visible) text
- **Explained Variance**: Typically 60-80% of total image variance
- **Result**: Emphasizes the overtext (newer writing)

#### 3.2.2 Spectral Quotient → Undertext

```python
Quotient = IR_band / Blue_band  # then inverted
```

| Band | Wavelength | Source |
|------|-----------|--------|
| Blue | 450–490nm | Band ~5 |
| IR | 850–950nm | Band ~17 |

- **Rationale**: Iron-gall ink (common in medieval manuscripts) reflects differently in IR vs. visible light
- **Result**: Enhances the undertext (older writing) relative to the overtext

### 3.3 Neural Network Architecture: Attention U-Net

#### 3.3.1 Architecture Diagram

```
Input (39×256×256)
    │
    ▼
┌─────────────────┐
│   Encoder       │
│ DoubleConv(64)  │ ──────────┐
│      ↓          │           │ Skip Connection
│ MaxPool + Conv  │           │
│    (128)        │ ─────┐    │
│      ↓          │      │    │
│ MaxPool + Conv  │      │    │
│    (256)        │ ──┐  │    │
│      ↓          │   │  │    │
│ MaxPool + Conv  │   │  │    │
│    (512)        │ ┐ │  │    │
│      ↓          │ │ │  │    │
│ MaxPool + Conv  │ │ │  │    │
│   (1024)        │ │ │  │    │
└────────┬────────┘ │ │  │    │
         │          │ │  │    │
    ┌────▼────┐     │ │  │    │
    │ Decoder │     │ │  │    │
    └────┬────┘     │ │  │    │
         │   ┌──────┘ │  │    │
         ├─▶│ Attention│  │    │
         │  │ Gate     │  │    │
         │  └──────────┘  │    │
         │       ▼        │    │
         │ ConvT(512)+Cat │    │
         │       ↓        │    │
         │  DoubleConv    │    │
         │       ↓        │    │
    ... (repeat 4 levels) ...  │
         │                     │
         ▼                     │
    Output (2×256×256)         │
    [Overtext, Undertext]      │
```

#### 3.3.2 Key Components

**DoubleConv Block**:
```python
Conv2d(3×3) → BatchNorm → ReLU → Conv2d(3×3) → BatchNorm → ReLU
```

**Attention Gate**:
```python
α = σ(ψ(ReLU(Wg·g + Wx·x)))  # Attention coefficient
output = x * α               # Weighted skip connection
```

Where:
- `g` = gating signal from decoder (what to look for)
- `x` = skip connection from encoder (where to look)
- `α` = learned attention weight (0–1)

**Purpose**: Focus computational resources on text regions, ignore background parchment.

#### 3.3.3 Model Specifications

| Layer | Input → Output | Parameters |
|-------|---------------|------------|
| inc | 39 → 64 | 112,576 |
| down1 | 64 → 128 | 221,696 |
| down2 | 128 → 256 | 885,760 |
| down3 | 256 → 512 | 3,540,480 |
| down4 | 512 → 1024 | 14,158,848 |
| up1 + att1 + conv1 | 1024 → 512 | 7,083,520 |
| up2 + att2 + conv2 | 512 → 256 | 1,771,776 |
| up3 + att3 + conv3 | 256 → 128 | 443,200 |
| up4 + att4 + conv4 | 128 → 64 | 110,880 |
| outc | 64 → 2 | 130 |
| **Total** | | **~31M** |

### 3.4 Loss Function

**Combined Loss** = 0.5×MSE + 0.3×L1 + 0.2×Edge

```python
class CombinedLoss:
    mse_loss  = MSE(pred, target)           # Pixel accuracy
    l1_loss   = L1(pred, target)            # Sharpness
    edge_loss = L1(Sobel(pred), Sobel(target))  # Edge preservation
    
    total = 0.5 * mse + 0.3 * l1 + 0.2 * edge
```

**Rationale**:
- **MSE**: Minimizes overall pixel error
- **L1**: Produces sharper edges (less blurry than MSE alone)
- **Edge**: Preserves text stroke boundaries using Sobel gradients

### 3.5 Training Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| Optimizer | Adam | lr=0.001 |
| Scheduler | Cosine Annealing | T_max=300, eta_min=1e-6 |
| Batch Size | 1 | With gradient accumulation (effective batch = 4) |
| Epochs | 300 | Best model saved on lowest **validation** loss |
| Patch Size | 256×256 | Randomly sampled from native-resolution images |
| Patch Stride | N/A | Random sampling (not grid) at full resolution |
| Mixed Precision | FP16 (autocast) | Enables training within 8 GB VRAM |

**Data Augmentation**:
- Horizontal flip (50% probability)
- Vertical flip (50% probability)
- 90° rotations (50% probability, random k∈{1,2,3})

### 3.5.1 Data Split Strategy

To ensure rigorous evaluation, the 36 available folios are split into three disjoint sets:

| Set | Ratio | ~Folios | Purpose |
|-----|-------|---------|--------|
| **Train** | 80% | ~29 | Model weight updates |
| **Validation** | 10% | ~4 | Model selection (best checkpoint saved on lowest val loss) |
| **Test** | 10% | ~3 | Final held-out evaluation (never seen during training or model selection) |

- **Reproducibility**: The split is seeded (`seed=42`) and persisted to `checkpoints_fullres/data_split.json`
- **Model Selection**: The best model is chosen by **validation loss**, not training loss — preventing overfitting
- **Test Evaluation**: After training completes, the best model is loaded and evaluated on the **test set** to report unbiased generalization metrics
- **No Data Leakage**: Validation and test folios are never used for gradient updates

### 3.6 Inference Pipeline

The trained model processes new folios using **overlapping patch inference** with **Gaussian blending**:

```python
def infer_full_resolution(model, msi_cube, patch_size=256, stride=32):
    # Create 2D Gaussian window for smooth blending
    gaussian_window = create_gaussian_window(patch_size, sigma=patch_size/3.5)
    
    for y in positions_y:
        for x in positions_x:
            patch = msi_cube[:, y:y+256, x:x+256]
            pred = model(patch)
            
            # Weighted accumulation
            output[:, y:y+256, x:x+256] += pred * gaussian_window
            weight[:, y:y+256, x:x+256] += gaussian_window
    
    return output / weight
```

**Key Parameters**:
- **Stride**: 32 pixels (87.5% overlap)
- **Blending**: Gaussian σ = patch_size / 3.5
- **Purpose**: Eliminate visible seams at patch boundaries

---

## 4. Results & Outputs

### 4.1 Output Files

For each processed folio:

| File | Description |
|------|-------------|
| `overtext.tif` | 32-bit float, 1024×1024 — visible text layer |
| `undertext.tif` | 32-bit float, 1024×1024 — recovered hidden text |
| `separation_preview.png` | Side-by-side comparison visualization |

### 4.2 Processing Statistics

| Metric | Value |
|--------|-------|
| Total source folios | 44 |
| Empty source folders | 8 (no MSI data) |
| Folios with valid MSI + targets | 36 |
| Training folios | ~29 (80%) |
| Validation folios | ~4 (10%) |
| Test folios (held-out) | ~3 (10%) |
| Processing time per folio | ~18 seconds |
| Total batch time | ~11 minutes |
| GPU memory usage | ~4 GB (NVIDIA CUDA) |

### 4.3 Quality Assessment

The overtext layer preserves visible text with high fidelity. The undertext layer reveals hidden writing by suppressing the overwriting layer. Model generalization is validated on **held-out test folios** that the model never saw during training or model selection. Some folios show minor horizontal banding artifacts in the undertext — this is an inherent characteristic of the patch-based training approach and does not significantly impact text readability.

---

## 5. Directory Structure

```
ChronoScribe_V2/
├── config.yaml                    # ← Configuration file (edit data_root here)
│
├── # --- Standard Resolution (1024×1024) ---
├── generate_all_targets.py        # Step 1: Create training targets
├── train_v2_improved.py           # Step 2: Train the neural network
├── batch_inference.py             # Step 3: Process all folios
├── run_model_inference_v2.py      # Single-folio inference (demo)
│
├── # --- Demos & Utilities ---
├── algorithm_demos/               # (Conceptual grouping)
│   ├── generate_hybrid_demo.py         # Morphological subtraction demo
│   ├── generate_inpainting_demo.py     # Inpainting-based separation demo
│   ├── generate_advanced_demo.py       # Improved median-based subtraction
│   └── generate_spectral_demo.py       # Spectral quotient visualization
├── init_data_split.py             # Utility: Create/Verify train/val/test split
│
├── targets/                       # Generated training targets (1024×1024)
│   └── Dante_{folio}/
│       ├── PC1.tif
│       ├── Quotient.tif
│       └── targets_visualization.png
│
├── checkpoints_v2/                # Trained model weights (1024×1024)
│   ├── attention_unet_best.pth
│   └── checkpoint_epoch_*.pth
│
├── batch_results_v2/              # Inference outputs (1024×1024)
│   └── Dante_{folio}/
│       ├── overtext.tif
│       ├── undertext.tif
│       └── separation_preview.png
│
├── # --- Full Resolution (native ~6132×8176) ---
├── generate_targets_fullres.py    # Step 1: Full-res target generation
├── train_v2_fullres.py            # Step 2: Full-res training
├── batch_inference_fullres.py     # Step 3: Full-res batch inference
│
├── targets_fullres/               # Generated targets (native resolution)
│   └── Dante_{folio}/
│       ├── PC1.tif
│       ├── Quotient.tif
│       └── targets_visualization.png
│
├── checkpoints_fullres/           # Trained model weights (full-res)
│   ├── best.pth                   # Best model (by validation loss)
│   ├── latest.pth                 # For resuming training
│   ├── data_split.json            # Persisted train/val/test folio split
│   └── epoch_N.pth               # Every 10 epochs
│
├── batch_results_fullres/         # Inference outputs (native resolution)
│   └── Dante_{folio}/
│       ├── overtext.tif
│       ├── undertext.tif
│       └── separation_preview.png
│
└── results_fullres/               # Training verification outputs
    ├── fullres_training_results.png
    ├── test_metrics.json           # Test-set evaluation results
    ├── fullres_overtext.tif
    └── fullres_undertext.tif
```

---

## 6. Usage Guide

### 6.1 Prerequisites

```
Python 3.8+
PyTorch 1.9+
CUDA 11.0+ (recommended)
Dependencies: tifffile, torchvision, scikit-learn, matplotlib, tqdm, scikit-image
```

### 6.2 Configuration

All scripts read from `config.yaml` in the project root. CLI arguments always override config values.

```yaml
# config.yaml — edit data_root when running on a different machine
data_root: "C:\\Dante Palimpsest for Kumarran"
patch_size: 256
epochs: 300
learning_rate: 0.001
```

### 6.3 Standard Resolution Workflow (1024×1024)

```bash
conda activate dl-env
python generate_all_targets.py
python train_v2_improved.py
python batch_inference.py
```

### 6.4 Full-Resolution Workflow (Native ~6132×8176)

#### Step 1: Generate Full-Resolution Targets

```bash
python generate_targets_fullres.py
```

To skip already-generated targets:
```bash
python generate_targets_fullres.py --skip-existing
```

#### Step 2: Train at Full Resolution

**Start fresh training:**
```bash
python train_v2_fullres.py
```

**Resume interrupted training:**
```bash
python train_v2_fullres.py --resume
```

**With custom parameters:**
```bash
python train_v2_fullres.py --epochs 500 --lr 0.0005
```

#### Step 3: Batch Inference at Full Resolution

```bash
python batch_inference_fullres.py
```

With a custom checkpoint:
```bash
python batch_inference_fullres.py --checkpoint checkpoints_fullres/epoch_100.pth
```

### 6.5 Pausing & Resuming Training

Training can be safely interrupted and resumed at any time:

| Action | How |
|--------|-----|
| **Pause** | Press `Ctrl+C` once in the terminal. The script will finish the current step, save a checkpoint, and exit. |
| **Force quit** | Press `Ctrl+C` twice. Progress since last checkpoint save may be lost. |
| **Resume** | Run `python train_v2_fullres.py --resume` |

On resume, the script restores:
- Model weights
- Optimizer state (Adam moments)
- Learning rate scheduler position
- Mixed-precision scaler state
- Best loss value
- Full loss history

### 6.6 CLI Reference

#### train_v2_fullres.py

| Argument | Default | Description |
|----------|---------|-------------|
| `--data-root` | from config.yaml | Path to dataset root |
| `--targets-dir` | `targets_fullres/` | Path to targets |
| `--checkpoint-dir` | `checkpoints_fullres/` | Checkpoint save directory |
| `--results-dir` | `results_fullres/` | Results directory |
| `--epochs` | 300 | Number of epochs |
| `--lr` | 0.001 | Learning rate |
| `--patch-size` | 256 | Training patch size |
| `--grad-accum` | 4 | Gradient accumulation steps |
| `--checkpoint-every` | 10 | Save every N epochs |
| `--val-ratio` | 0.10 | Fraction of folios for validation |
| `--test-ratio` | 0.10 | Fraction of folios for test |
| `--seed` | 42 | Random seed for reproducible data split |
| `--resume` | — | Resume from latest checkpoint |

#### generate_targets_fullres.py

| Argument | Default | Description |
|----------|---------|-------------|
| `--data-root` | from config.yaml | Path to dataset root |
| `--output-dir` | `targets_fullres/` | Output directory |
| `--skip-existing` | — | Skip already-generated targets |

#### batch_inference_fullres.py

| Argument | Default | Description |
|----------|---------|-------------|
| `--data-root` | from config.yaml | Path to dataset root |
| `--checkpoint` | `checkpoints_fullres/best.pth` | Model checkpoint |
| `--folio` | — | Process only a specific folio (optional) |
| `--output-dir` | `batch_results_fullres/` | Output directory |
| `--stride` | 32 | Inference stride (smaller = smoother) |

### 6.7 Running on a Different Machine

1. Copy the entire `ChronoScribe_V2/` folder to the new machine
2. Edit `config.yaml` and set `data_root` to the dataset path on that machine
3. Run scripts as normal — no code changes needed

Alternatively, use the `--data-root` flag without editing config:
```bash
python train_v2_fullres.py --resume --data-root "D:\Datasets\Dante Palimpsest"
```

### 6.8 Using Pre-trained Model

```python
import torch
from batch_inference import AttentionUNet, load_msi_cube, infer_full_resolution

# Load model
checkpoint = torch.load("checkpoints_v2/attention_unet_best.pth")
model = AttentionUNet(n_spectral_bands=39, n_output_channels=2)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Load and process new folio
msi_cube, _ = load_msi_cube("path/to/folio")
prediction = infer_full_resolution(model, msi_cube)

overtext = prediction[0]   # Channel 0
undertext = prediction[1]  # Channel 1
```

---

## 7. Scientific Foundation

### 7.1 Key References

1. **Multispectral Imaging for Manuscripts**: Easton, R.L., et al. (2010). "Standardized system for multispectral imaging of palimpsests."

2. **U-Net Architecture**: Ronneberger, O., et al. (2015). "U-Net: Convolutional Networks for Biomedical Image Segmentation."

3. **Attention Gates**: Oktay, O., et al. (2018). "Attention U-Net: Learning Where to Look for the Pancreas."

4. **PCA for Spectral Unmixing**: Keshava, N., & Mustard, J.F. (2002). "Spectral unmixing."

### 7.2 Innovation Highlights

| Innovation | Benefit |
|------------|---------|
| Attention Gates | Focuses on text regions, ignores background |
| Dual-Head Output | Simultaneous overtext and undertext prediction |
| Combined Loss | Balances accuracy, sharpness, and edge preservation |
| Patch-Based Training | 16× more training samples from limited data |
| Gaussian Blending | Seamless full-resolution output |

---

## 8. Limitations & Future Work

### 8.1 Current Limitations

1. **Dataset Size**: 36 folios from a single manuscript (split 80/10/10 into train/val/test)
2. **Patch Artifacts**: Some horizontal banding in undertext output
3. **Manuscript-Specific**: May require retraining for different manuscripts

### 8.2 Proposed Improvements

- Perceptual loss (VGG features) for better visual quality
- Transformer-based architecture for larger receptive field
- Multi-scale training for resolution independence
- Self-supervised pretraining on unlabeled manuscript data

---

## 9. Contact & Attribution

**Project**: ChronoScribe V2 — Palimpsest Layer Separation  
**Version**: 2.1.0  
**Dataset**: Dante Palimpsest for Kumarran  
**Implementation**: Attention U-Net with PyTorch

---

*This documentation is intended for technical review and project presentation. All processing parameters and model weights are reproducible using the provided codebase.*
