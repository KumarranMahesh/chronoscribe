<p align="center">
  <img src="assets/banner.png" alt="ChronoScribe Banner" width="100%"/>
</p>

<h1 align="center">ChronoScribe</h1>

<p align="center">
  <b>AI-Aided Palimpsest Layer Separation</b><br/>
  <i>Recovering hidden medieval text from multispectral manuscript images using deep learning</i>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"/></a>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.0+"/>
  <img src="https://img.shields.io/badge/CUDA-11.8+-76B900?logo=nvidia&logoColor=white" alt="CUDA 11.8+"/>
</p>

---

## Overview

A **palimpsest** is a manuscript where the original writing has been scraped off and overwritten with new text — a common practice in medieval Europe when parchment was scarce. Famous examples include the **Archimedes Palimpsest** and the **Codex Ephraemi Rescriptus**.

**ChronoScribe** is a research-grade deep learning system that computationally separates the **undertext** (hidden, older writing) from the **overtext** (visible, newer writing) in the [Dante Palimpsest](https://en.wikipedia.org/wiki/Palimpsest), using 39-band multispectral imaging data spanning UV (365 nm) to near-infrared (1050 nm).

### Key Results

| Metric | Overtext | Undertext |
|--------|----------|-----------|
| **Test Loss** | — | — |
| **Test SSIM** | — | — |
| **Combined** | **0.0938** | **0.7372** |

> Evaluated on 3 held-out test folios (`Dante_006v`, `Dante_084v`, `Dante_29r`) never seen during training or model selection.

---

## Architecture

**Residual Attention U-Net with Spectral Encoder** (~33M parameters)

```mermaid
flowchart LR
    subgraph Input
        MSI["39-Band\nHypercube"]
    end

    subgraph Model["Residual Attention U-Net"]
        SE["Spectral Encoder\n1×1 Conv (39→64)"]
        ENC["Encoder\n64→128→256→512→1024"]
        BN["Bottleneck\n1024 + Dropout"]
        DEC["Decoder\n+ Attention Gates"]
        OUT["Output\n1×1 Conv (64→2)"]
    end

    subgraph Output
        OT["Overtext\nLayer"]
        UT["Undertext\nLayer"]
    end

    MSI --> SE --> ENC --> BN --> DEC --> OUT
    OUT --> OT
    OUT --> UT
```

**Design highlights:**

| Component | Purpose |
|-----------|---------|
| **Spectral Encoder** (1×1 conv) | Learnable band weighting — a trainable PCA that finds optimal spectral combinations |
| **Residual Double Convolutions** | Skip connections within each block prevent vanishing gradients |
| **Attention Gates** | Focus on text regions, suppress parchment background |
| **No Sigmoid Output** | Raw regression preserves full dynamic range; clamped only at inference |
| **Multi-Component Loss** | `0.4×MSE + 0.3×(1−SSIM) + 0.2×EdgeL1 + 0.1×L1` |

---

## How It Works

Since no ground truth exists for palimpsests, we generate **pseudo-targets** using classical signal processing, then train a neural network to learn the non-linear separation:

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        TARGET GENERATION                                │
│                                                                        │
│  PCA (PC1)              → Overtext target  (dominant spectral variance)│
│  IR/Blue Quotient       → Undertext target (iron-gall ink response)    │
│  MNF Transform          → Enhanced undertext (noise-adjusted PCA)      │
│  RX Anomaly Detection   → Faint-text anomaly map                       │
└──────────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                         TRAINING                                        │
│                                                                        │
│  39-band MSI cube  ──▶  Residual Attention U-Net  ──▶  2-channel output│
│                         (256×256 patches, FP16)         (over + under) │
│                                                                        │
│  Loss = 0.4×MSE + 0.3×(1−SSIM) + 0.2×EdgeL1 + 0.1×L1                 │
└──────────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                        INFERENCE                                        │
│                                                                        │
│  Full-resolution folio → Overlapping patches (stride=32, 87.5% overlap)│
│                        → Gaussian-weighted blending (seamless output)  │
│                        → CLAHE post-processing (contrast enhancement)  │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Sample Results

AI-separated layers from the Dante Palimpsest. The model learns to isolate text layers that are invisible to the naked eye:

<p align="center">
  <img src="assets/sample_separation_5r.jpg" width="30%" alt="Dante 5r — AI Separation"/>
  <img src="assets/sample_separation_3r.jpg" width="30%" alt="Dante 3r — AI Separation"/>
  <img src="assets/sample_separation_13r.jpg" width="30%" alt="Dante 13r — AI Separation"/>
</p>
<p align="center"><i>AI-generated undertext separation on three Dante Palimpsest folios (5r, 3r, 13r)</i></p>

<p align="center">
  <img src="assets/target_pca_5r.jpg" width="45%" alt="PCA Target"/>
  <img src="assets/prediction_unet_5r.jpg" width="45%" alt="U-Net Prediction"/>
</p>
<p align="center"><i>Left: PCA-derived target. Right: Neural network prediction (smoother, denoised).</i></p>

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/KumarranMahesh/chronoscribe.git
cd chronoscribe
pip install -r requirements.txt
```

### 2. Set Dataset Path

```bash
# Linux / macOS
export CHRONOSCRIBE_DATA_ROOT="/path/to/Dante Palimpsest"

# Windows (PowerShell)
$env:CHRONOSCRIBE_DATA_ROOT = "C:\path\to\Dante Palimpsest"
```

### 3. Run the Full Pipeline

```bash
cd src

# Full pipeline: targets → train → infer → evaluate
python run_pipeline.py

# Or run steps individually:
python targets.py          # Generate pseudo-ground-truth targets
python train.py            # Train the model
python inference.py        # Run inference on all folios
python evaluate.py         # Evaluate on test set
```

### 4. Use a Pre-trained Model

```python
import torch
from src.model import ResidualAttentionUNet
from src.data_loader import load_msi_cube
from src.inference import infer_full_resolution

# Load model
ckpt = torch.load("checkpoints/best.pth", map_location="cuda")
model = ResidualAttentionUNet(n_spectral_bands=39, n_output_channels=2).cuda()
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Process a folio
cube, _ = load_msi_cube("/path/to/Dante_5r", target_bands=39)
prediction = infer_full_resolution(model, cube)

overtext  = prediction[0].numpy()   # Channel 0
undertext = prediction[1].numpy()   # Channel 1
```

---

## Project Structure

```
chronoscribe/
├── README.md                 # You are here
├── LICENSE                   # MIT License
├── requirements.txt          # Python dependencies
├── CITATION.cff              # Machine-readable citation
│
├── src/                      # ★ Main source code
│   ├── config.py             # Centralised configuration
│   ├── model.py              # Residual Attention U-Net (~33M params)
│   ├── losses.py             # Combined loss (MSE + SSIM + Edge + L1)
│   ├── data_loader.py        # MSI hypercube loader with spectral normalisation
│   ├── targets.py            # Pseudo-ground-truth generation (PCA, Quotient, MNF, RX)
│   ├── train.py              # Training loop (mixed precision, early stopping)
│   ├── inference.py          # Gaussian-blended patch inference
│   ├── evaluate.py           # Quantitative evaluation (PSNR, SSIM, MAE)
│   └── run_pipeline.py       # One-command pipeline orchestrator
│
├── docs/                     # Documentation
│   ├── TECHNICAL.md          # In-depth technical documentation
│   ├── V2_TECHNICAL.md       # V2 architecture documentation (historical)
│   └── DATA_FORMAT.md        # Dataset format specification
│
├── legacy/                   # Earlier versions (for reference)
│   ├── v1/                   # Original single-folio prototype
│   └── v2/                   # Multi-folio Attention U-Net
│
├── assets/                   # Images for README
│
│   # ── Not tracked by git (see .gitignore) ──
├── data/                     # MSI dataset (local only)
├── checkpoints/              # Model weights (local only)
├── targets/                  # Generated targets (local only)
└── results/                  # Output (local only)
```

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| **Model** | Residual Attention U-Net (~33M params) |
| **Input** | 39 spectral bands (365–1050 nm) |
| **Output** | 2 channels (overtext + undertext) |
| **Optimizer** | AdamW (lr=3×10⁻⁴, weight decay=10⁻⁴) |
| **LR Schedule** | Cosine Annealing → 10⁻⁶ |
| **Patch Size** | 256 × 256 |
| **Effective Batch** | 4 (gradient accumulation) |
| **Precision** | FP16 mixed precision (8 GB VRAM) |
| **Epochs** | 300 (early stopping, patience=30) |
| **Data Split** | 80% train / 10% val / 10% test (seeded) |

---

## Documentation

- **[Technical Documentation](docs/TECHNICAL.md)** — Comprehensive line-by-line explanation of the architecture, math, and training strategy
- **[Dataset Format](docs/DATA_FORMAT.md)** — MSI file naming conventions, spectral band layout, and data requirements
- **[V2 Documentation](docs/V2_TECHNICAL.md)** — Historical reference for the Attention U-Net predecessor

---

## References

1. Easton, R.L., et al. (2010). *Standardized system for multispectral imaging of palimpsests.*
2. Ronneberger, O., et al. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.*
3. Oktay, O., et al. (2018). *Attention U-Net: Learning Where to Look for the Pancreas.*
4. Keshava, N., & Mustard, J.F. (2002). *Spectral unmixing.*

---

## Acknowledgements

- **Dr. Gregory Heyworth** — Project advisor, domain expertise in manuscript recovery and multispectral imaging
- **Prof. Ekta Vats** — Guidance and academic mentorship

---

## Citation

If you use ChronoScribe in your research, please cite:

```bibtex
@software{mahesh2026chronoscribe,
  author    = {Mahesh, Kumarran},
  title     = {ChronoScribe: AI-Aided Palimpsest Layer Separation},
  year      = {2026},
  url       = {https://github.com/KumarranMahesh/chronoscribe},
  license   = {MIT}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE).

<p align="center"><i>Built for digital humanities research</i></p>
