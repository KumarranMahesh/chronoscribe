# ChronoScribe V3 — Comprehensive Technical Documentation

This document provides a deep, line-by-line explanation of the technical architecture, mathematical foundations, and implementation details of the ChronoScribe V3 pipeline for multispectral palimpsest separation.

## Table of Contents
1. [System Architecture Overview](#1-system-architecture-overview)
2. [Data Pipeline & Pre-processing (`data_loader.py`)](#2-data-pipeline--pre-processing-data_loaderpy)
3. [Target Generation Methodology (`targets.py`)](#3-target-generation-methodology-targetspy)
4. [Neural Network Architecture (`model.py`)](#4-neural-network-architecture-modelpy)
5. [Advanced Loss Function (`losses.py`)](#5-advanced-loss-function-lossespy)
6. [Training Strategy (`train.py`)](#6-training-strategy-trainpy)
7. [Inference Pipeline (`inference.py`)](#7-inference-pipeline-inferencepy)
8. [Evaluation (`evaluate.py`)](#8-evaluation-evaluatepy)

---

## 1. System Architecture Overview

ChronoScribe V3 shifts away from the pixel-to-pixel mapping of standard image translation to a **spectral-to-spatial-to-semantic** hierarchy. The core challenge in separating the Dante Palimpsest is that the undertext (iron-gall ink) and overtext (newer ink) overlap not just spatially, but spectrally. 

The V3 system addresses this by:
1. Processing the full 39-band hypercube simultaneously.
2. Generating physically-grounded mathematical approximations (pseudo-targets) of the missing ground truth.
3. Training a Residual Attention U-Net to map the 39-band cube to a 2-channel semantic output (Overtext, Undertext), using a custom multi-objective loss function that preserves perceptual structure (SSIM) and high-frequency edges (Sobel L1).

---

## 2. Data Pipeline & Pre-processing (`data_loader.py`)

The dataset comprises 44 folios, each captured across 39 spectral bands (ranging from 365nm UV to 1050nm IR) at ~7400×7400 pixels.

### Spectral Resolution Normalisation (`_normalise_band_percentile`)
A critical flaw in standard data loading is per-band min-max normalization, which stretches the dynamic range of a dark IR band to match a bright Blue band, destroying the relative spectral ratio between bands. 

V3 solves this with **global percentile normalization**:
```python
p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
img = np.clip(img, p1, p99)
img = (img - p1) / (p99 - p1 + 1e-8)
```
By clipping at the 1st and 99th percentiles, we discard hot/dead pixels introduced by camera sensor noise. The subsequent scaling maps the remaining core data strictly to `[0, 1]`.

### Band Interpolation & Padding (`load_msi_cube`)
Not all folios have exactly 39 bands (e.g., `Dante_85r` has 32). The script dynamically checks `cube.shape[0]`. If it is less than `target_bands` (39), it zero-pads the tensor along the channel dimension. The neural network's `Spectral Encoder` learns to ignore these zero-padded bands, ensuring consistent input dimensions without complex tensor reshaping logic.

### Patch Extraction (`extract_random_patches`)
Native resolution is memory-prohibitive (~8GB per tensor). We extract 256×256 random overlapping patches during training. 
- **Data Augmentation**: To prevent overfitting, we apply random horizontal/vertical flips, 90° rotations, and a random intensity jitter (`factor = random.uniform(0.95, 1.05)`). The jitter simulates slight fluctuations in camera illumination across different scanning sessions.

---

## 3. Target Generation Methodology (`targets.py`)

Because there is no ground truth for palimpsests, we generate "pseudo-targets" using classical signal processing and remote sensing techniques. The network will use these approximations to learn the underlying non-linear separation.

### Overtext Target: Principal Component Analysis (PC1)
The visible overtext dominates the visual variance of the page.
By applying PCA across the spectral dimension, the first principal component (PC1) isolates the signal with the highest variance. Mathematically, it projects the 39D pixel vectors onto the axis of maximum spread — which, almost universally in these manuscripts, corresponds to the dark overtext against the bright parchment.
- **Output**: Used directly as the target for the Overtext channel.

### Undertext Signal 1: The Spectral Quotient
Iron-gall ink (undertext) behaves differently under Infrared (IR) versus Blue light compared to the overtext ink.
- Under IR light (~850nm+), iron-gall ink becomes highly transparent (invisible).
- Under Blue light (~450nm), it remains dark.
- **Quotient = IR / (Blue + ε)**: By dividing the IR band by the Blue band, the undertext (which disappears in IR but is dark in Blue) results in a high value (bright), while the overtext (dark in both) and parchment (bright in both) roughly cancel out. We invert this to yield dark undertext.

### Undertext Signal 2: Minimum Noise Fraction (MNF)
MNF is a noise-adjusted PCA standard in hyperspectral remote sensing.
1. Estimate the noise covariance matrix $C_N$ from homogeneous regions (or adjacent pixels).
2. Diagonalise $C_N$ to whiten the noise (equal variance across all bands).
3. Perform standard PCA on the noise-whitened data.
- **Why?**: Standard PCA ranks components by *variance*, but high variance can just be high noise. MNF ranks by *Signal-to-Noise Ratio (SNR)*. Faint undertext traces that PCA misses are often isolated in early MNF components (typically MNF Component 1 or 2).

### Undertext Signal 3: Reed-Xiaoli (RX) Anomaly Detection
RX calculates the Mahalanobis distance of every pixel against the global background mean:
$$ RX(x) = (x - \mu)^T C^{-1} (x - \mu) $$
where $\mu$ is the mean spectrum and $C$ is the covariance matrix.
- **Behavior**: Pixels matching the common background (parchment, overtext) get low scores. Pixels with rare spectral signatures get high scores. In practice for Dante, text isn't "rare" enough, so RX contributes minimally, but acts as a safety net for extremely faint chemical traces.

**Final Composite**: The training loop loads PC1 as the Overtext target, and the Quotient as the primary Undertext target. The network learns to smooth the noise in the Quotient using the rich data of the 39-band cube.

---

## 4. Neural Network Architecture (`model.py`)

The model is a **Residual Attention U-Net** with ~32.8M parameters.

### Spectral Encoder
```python
self.in_conv = nn.Sequential(
    nn.Conv2d(in_channels, 64, kernel_size=1),
    nn.BatchNorm2d(64),
    nn.ReLU(inplace=True)
)
```
Instead of immediately convolving spatially (3×3), the network starts with a 1×1 convolution. A 1×1 convolution across `in_channels` (39) is mathematically identical to a linear combination of the spectral bands for each pixel. It learns a data-driven PCA, compressing the 39 bands into 64 robust feature maps before spatial processing begins.

### Residual Double Convolutions (`ResidualDoubleConv`)
Standard U-Nets suffer from vanishing gradients when deep. We wrap the standard `Conv2d -> BN -> ReLU -> Conv2d -> BN` sequence in a residual skip connection:
$$ F(x) = Activation( \mathcal{H}(x) + x ) $$
If the channel dimensions or spatial dimensions don't match, a 1×1 projection convolution reshapes $x$ so it can be added to $\mathcal{H}(x)$. This ensures gradients flow cleanly and the network can easily learn the identity function if needed.

### Attention Gates (`AttentionGate`)
At each upsampling step in the decoder, before concatenating the skip connection from the encoder, we pass the features through an Attention Gate.
- **Mechanism**: It takes the gating signal $g$ (from the decoder, representing global, semantic context) and the features $x$ (from the encoder, representing local, high-res spatial details).
- It computes a spatial attention map $\alpha \in [0,1]$.
- $x_{out} = \alpha \cdot x$.
- **Why?**: The network learns to physically "fade out" regions of the encoder feature maps that belong to parchment or noise, forcing the network to focus exclusively on the text strokes.

### Output Layer
```python
self.out_conv = nn.Conv2d(64, out_channels, kernel_size=1)
# No sigmoid activation
```
We remove the terminal Sigmoid layer. Sigmoids compress outputs into `(0, 1)`, which heavily squashes gradients when predictions are near 0 or 1 (the vanishing gradient problem). We output raw logits and only clamp to `[0, 1]` during inference.

---

## 5. Advanced Loss Function (`losses.py`)

Simple MSE (Mean Squared Error) creates blurry images because it averages out uncertain boundaries. V3 uses a custom `CombinedLoss` evaluated entirely in single-precision (FP32) to prevent NaN instability.

### Structural Similarity Index (SSIM)
We implement a differentiable 11×11 Gaussian windowed SSIM.
$$ SSIM(x, y) = \frac{(2\mu_x\mu_y + c_1)(2\sigma_{xy} + c_2)}{(\mu_x^2 + \mu_y^2 + c_1)(\sigma_x^2 + \sigma_y^2 + c_2)} $$
- SSIM penalizes changes in luminance, contrast, and structural covariance independently. It highly penalizes breaking a continuous text stroke.
- **NaN Guard**: Due to floating point errors in variance computation ($\sigma^2 = \operatorname{E}[X^2] - \operatorname{E}[X]^2$), $\sigma^2$ can become slightly negative, causing NaNs. We enforce `torch.clamp(sigma_sq, min=0)`.

### Sobel Edge Loss (`SobelEdgeLoss`)
We calculate the spatial gradients (derivatives) $G_x$ and $G_y$ using fixed 3×3 Sobel filters.
```python
# Normalized Sobel to prevent exploding gradients
sobel_x = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] / 4.0
```
The loss is the L1 norm between the edges of the prediction and the target. This heavily penalizes the network for creating fuzzy edges around letters.

### Total Loss Composition
```python
loss = (0.4 * mse) + (0.3 * (1 - ssim_val)) + (0.2 * edge_loss) + (0.1 * l1_loss)
```

---

## 6. Training Strategy (`train.py`)

### Numerical Stability (NaN Safeguards)
Training in FP16 (Mixed Precision) with a deep UNet on complex spectral data is unstable. We implement multiple safeguards:
1. **FP32 Loss Calculation**: As soon as the network outputs its prediction, the prediction and target are cast to `float32`.
2. **Gradient Clipping**: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` prevents exploding gradients.
3. **NaN/Inf Skips**: If `torch.isnan(loss)` is true, the batch is silently skipped. `n_accum_in_window` tracks how many valid batches actually accumulated gradients. The `GradScaler.step()` is only called if valid gradients exist.

### Learning Rate & Optimizer
- **Optimizer**: `AdamW` (Adam with decoupled Weight Decay of 1e-4). This regularizes the 32M parameters to prevent overfitting.
- **LR Scheduler**: `CosineAnnealingLR`. Starts at 3e-4, slowly decays to 1e-6 following a cosine curve across the 300 epochs.

---

## 7. Inference Pipeline (`inference.py`)

Because 7400×7400 tensors cause CUDA Out-of-Memory, we process the full image via overlapping sliding windows (patches).

### Gaussian Blending
If patches are stitched rigidly edge-to-edge, distinct lattice lines appear. 
Instead, we extract patches with an 87.5% overlap (stride = 32 on a 256 patch limit).
We multiply every extracted patch by a 2D Gaussian window:
```python
coords = torch.arange(size) - (size - 1) / 2
g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
g2d = g1d.unsqueeze(1) * g1d.unsqueeze(0)
```
The center of the patch has a weight of 1.0, and the edges taper to near 0.
We accumulate `output += pred * gauss` and a corresponding `weight += gauss` map. Finally, `result = output / weight`. This seamlessly interpolates predictions, erasing all boundary artifacts.

### CLAHE Post-Processing (`_clahe_enhance`)
Raw outputs often lack perceptual "punch". We apply *Contrast-Limited Adaptive Histogram Equalisation* (CLAHE). It locally enhances contrast in small tiles (grid=8) while preventing noise over-amplification in uniform areas (via the clip limit).

---

## 8. Evaluation (`evaluate.py`)

The pipeline tracks quality quantitatively across the Test Set folios.
It regenerates the full-resolution target PC1/Quotient arrays, runs the inference pipeline, and compares them:
- **PSNR (Peak Signal-to-Noise Ratio)**: Logarithmic measure of absolute pixel-level error.
- **SSIM**: Evaluates structural fidelity between the separated layer and the target.
- **MAE**: Mean Absolute Error.

*End of Document*
