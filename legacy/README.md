# Legacy Code

This directory contains earlier versions of ChronoScribe, preserved for reference and reproducibility.

## `v1/` — Original Prototype

The initial single-folio proof-of-concept. Trained a vanilla U-Net on a single folio (`Dante_5r`) with PCA-generated targets. Key limitations:
- Single-folio training (no generalization)
- No validation/test split
- Min-max normalization (destroys spectral ratios)

## `v2/` — Attention U-Net (Multi-Folio)

Full-resolution multi-folio system with Attention U-Net (~31M parameters). Introduced:
- Multi-folio training with 80/10/10 split
- Attention gates for text-region focus
- Dual-head output (overtext + undertext)
- Combined loss (MSE + L1 + Edge)
- Gaussian-blended patch inference

The production version (`src/`) builds upon V2 with:
- Residual connections (better gradient flow)
- Spectral encoder (learnable band weighting)
- SSIM loss component (structural preservation)
- MNF and RX anomaly targets (richer pseudo-ground-truth)
- Early stopping and cosine annealing
