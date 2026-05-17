"""
ChronoScribe V3 — Inference with Gaussian-Blended Patches
===========================================================
Run the trained model on folios to produce separated layers:
  - Overlapping patch inference (87.5% overlap at stride=32)
  - Gaussian-weighted blending for seamless output
  - CLAHE contrast enhancement post-processing
  - Single-folio and batch modes

Author: ChronoScribe Project
Version: 3.0.0
"""

import os
import gc
import argparse

import torch
import numpy as np
from torch.amp import autocast
from torchvision.transforms import functional as TF
from tifffile import imwrite
from tqdm import tqdm
import matplotlib.pyplot as plt

from config import (
    DATA_ROOT, CHECKPOINT_DIR, RESULTS_DIR,
    DEVICE, INFERENCE_STRIDE, INFERENCE_PATCH, N_OUTPUT_CHANNELS,
)
from model import ResidualAttentionUNet
from data_loader import get_all_folios, load_msi_cube


# ============================================================================
# GAUSSIAN WINDOW
# ============================================================================

def _gaussian_window(size: int, sigma: float | None = None) -> torch.Tensor:
    """2-D Gaussian blending window."""
    if sigma is None:
        sigma = size / 3.5
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g2d = g1d.unsqueeze(1) * g1d.unsqueeze(0)
    return g2d / g2d.max()


# ============================================================================
# CLAHE POST-PROCESSING
# ============================================================================

def _clahe_enhance(img: np.ndarray, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    """Apply CLAHE (Contrast-Limited Adaptive Histogram Equalisation).

    Enhances local contrast of text without blowing out the background.
    Falls back to simple percentile stretch if skimage is unavailable.
    """
    try:
        from skimage.exposure import equalize_adapthist
        return equalize_adapthist(img, clip_limit=clip_limit / 100.0,
                                  kernel_size=img.shape[0] // grid).astype(np.float32)
    except ImportError:
        # Fallback: percentile stretch
        p2, p98 = np.percentile(img, 2), np.percentile(img, 98)
        if p98 > p2:
            return np.clip((img - p2) / (p98 - p2), 0, 1).astype(np.float32)
        return img


# ============================================================================
# INFERENCE
# ============================================================================

def infer_full_resolution(
    model: torch.nn.Module,
    msi_cube: torch.Tensor,
    patch_size: int = INFERENCE_PATCH,
    stride: int = INFERENCE_STRIDE,
    device: torch.device = DEVICE,
) -> torch.Tensor:
    """Patch-based inference with Gaussian blending.

    Returns:
        Tensor (n_out, H, W) with values clamped to [0, 1].
    """
    model.eval()
    _, H, W = msi_cube.shape

    output = torch.zeros(N_OUTPUT_CHANNELS, H, W, device=device)
    weight = torch.zeros(1, H, W, device=device)

    gauss = _gaussian_window(patch_size).to(device)

    # Compute patch positions
    ys = list(range(0, H - patch_size + 1, stride))
    xs = list(range(0, W - patch_size + 1, stride))
    if ys[-1] + patch_size < H:
        ys.append(H - patch_size)
    if xs[-1] + patch_size < W:
        xs.append(W - patch_size)

    with torch.no_grad():
        for y in tqdm(ys, desc="  Inferring", leave=False):
            for x in xs:
                patch = msi_cube[:, y:y+patch_size, x:x+patch_size].unsqueeze(0).to(device)

                with autocast("cuda"):
                    pred = model(patch).squeeze(0).float()

                output[:, y:y+patch_size, x:x+patch_size] += pred * gauss
                weight[:, y:y+patch_size, x:x+patch_size] += gauss

    result = output / weight.clamp(min=1e-8)
    return torch.clamp(result, 0.0, 1.0).cpu()


# ============================================================================
# SINGLE-FOLIO PROCESSING
# ============================================================================

def process_folio(
    folio_name: str,
    model: torch.nn.Module,
    n_bands: int,
    data_root: str,
    output_dir: str,
    patch_size: int,
    stride: int,
    apply_clahe: bool = True,
) -> bool:
    """Process a single folio and save results."""
    folio_path = os.path.join(data_root, folio_name)
    folio_out  = os.path.join(output_dir, folio_name)

    cube, band_info = load_msi_cube(folio_path, target_bands=n_bands)
    if cube is None:
        print(f"  ⚠ {folio_name}: No valid bands")
        return False

    os.makedirs(folio_out, exist_ok=True)

    # Inference
    prediction = infer_full_resolution(model, cube, patch_size, stride)

    overtext  = prediction[0].numpy()
    undertext = prediction[1].numpy()

    # Save raw TIFF (32-bit float)
    imwrite(os.path.join(folio_out, "overtext.tif"), overtext.astype(np.float32))
    imwrite(os.path.join(folio_out, "undertext.tif"), undertext.astype(np.float32))

    # CLAHE-enhanced versions
    if apply_clahe:
        overtext_enh  = _clahe_enhance(overtext)
        undertext_enh = _clahe_enhance(undertext)
        imwrite(os.path.join(folio_out, "overtext_enhanced.tif"), overtext_enh)
        imwrite(os.path.join(folio_out, "undertext_enhanced.tif"), undertext_enh)
    else:
        overtext_enh = overtext
        undertext_enh = undertext

    # Visualisation
    actual_bands = min(len(band_info), cube.shape[0])
    mid = actual_bands // 2

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Row 1: Input + Raw outputs
    axes[0, 0].imshow(cube[mid].numpy(), cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title(f"Input (Band {mid})")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(overtext, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("Overtext (Raw)")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(undertext, cmap="gray", vmin=0, vmax=1)
    axes[0, 2].set_title("Undertext (Raw)")
    axes[0, 2].axis("off")

    # Row 2: Enhanced + Composite
    axes[1, 0].imshow(overtext_enh, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title("Overtext (Enhanced)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(undertext_enh, cmap="gray", vmin=0, vmax=1)
    axes[1, 1].set_title("Undertext (Enhanced)")
    axes[1, 1].axis("off")

    # Colour composite: Overtext=Green, Undertext=Magenta
    composite = np.zeros((*overtext.shape, 3), dtype=np.float32)
    composite[:, :, 0] = undertext_enh
    composite[:, :, 1] = overtext_enh
    composite[:, :, 2] = undertext_enh
    axes[1, 2].imshow(composite)
    axes[1, 2].set_title("Composite (Green=Over, Magenta=Under)")
    axes[1, 2].axis("off")

    plt.suptitle(f"{folio_name} — Layer Separation", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(folio_out, "preview.png"), dpi=150, bbox_inches="tight")
    plt.close()

    del cube, prediction
    gc.collect()
    torch.cuda.empty_cache()

    return True


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="ChronoScribe V3 — Inference")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--checkpoint", default=os.path.join(CHECKPOINT_DIR, "best.pth"))
    parser.add_argument("--output-dir", default=RESULTS_DIR)
    parser.add_argument("--folio", default=None, help="Single folio (omit for batch)")
    parser.add_argument("--stride", type=int, default=INFERENCE_STRIDE)
    parser.add_argument("--patch-size", type=int, default=INFERENCE_PATCH)
    parser.add_argument("--no-clahe", action="store_true")
    args = parser.parse_args()

    print("=" * 70)
    print("CHRONOSCRIBE V3 — INFERENCE")
    print("=" * 70)
    print(f"  Device:     {DEVICE}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Stride:     {args.stride}")
    print("=" * 70)

    # Load model
    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        print("   Run train.py first!")
        return

    ckpt = torch.load(args.checkpoint, map_location=DEVICE)
    n_bands = ckpt.get("n_spectral_bands", 39)

    model = ResidualAttentionUNet(n_bands, N_OUTPUT_CHANNELS).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  ✓ Model loaded (epoch {ckpt.get('epoch', '?')})")

    # Folios
    if args.folio:
        folios = [args.folio]
    else:
        folios = get_all_folios(args.data_root)
    print(f"  Processing {len(folios)} folio(s)\n")

    os.makedirs(args.output_dir, exist_ok=True)

    success, skip, fail = 0, 0, []
    for folio in folios:
        # Resume support: skip folios that already have output
        folio_out = os.path.join(args.output_dir, folio)
        if (os.path.isfile(os.path.join(folio_out, "overtext.tif")) and
            os.path.isfile(os.path.join(folio_out, "undertext.tif"))):
            skip += 1
            continue

        print(f"  → {folio}")
        try:
            ok = process_folio(
                folio, model, n_bands, args.data_root, args.output_dir,
                args.patch_size, args.stride, apply_clahe=not args.no_clahe,
            )
            if ok:
                success += 1
            else:
                fail.append(folio)
        except Exception as e:
            print(f"    ❌ {e}")
            fail.append(folio)

    print("\n" + "=" * 70)
    print(f"✓ Processed: {success}/{len(folios)}" + (f"  (skipped {skip} already done)" if skip else ""))
    if fail:
        print(f"✗ Failed: {fail}")
    print(f"Results: {args.output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
