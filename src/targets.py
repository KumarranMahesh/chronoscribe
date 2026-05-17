"""
ChronoScribe V3 — Multi-Method Target Generation
==================================================
Generates pseudo-ground-truth training targets for palimpsest separation:
  - PC1 (PCA component 1)        → Overtext target
  - Spectral Quotient (IR/Blue)  → Undertext target
  - MNF (Minimum Noise Fraction) → Enhanced undertext signal
  - RX Anomaly Detection         → Faint-text anomaly map

Author: ChronoScribe Project
Version: 3.0.0
"""

import os
import argparse
import numpy as np
import torch
from tifffile import imwrite
from sklearn.decomposition import PCA
from tqdm import tqdm
import matplotlib.pyplot as plt

from config import DATA_ROOT, TARGETS_DIR, BLUE_WAVELENGTH_RANGE, IR_WAVELENGTH_RANGE
from data_loader import (
    get_all_folios,
    load_msi_cube,
    discover_bands,
    find_band_index,
)


# ============================================================================
# TARGET GENERATION METHODS
# ============================================================================

def _to_2d(cube_tensor: torch.Tensor) -> np.ndarray:
    """Reshape (n_bands, H, W) tensor → (H*W, n_bands) numpy for sklearn."""
    n, H, W = cube_tensor.shape
    return cube_tensor.permute(1, 2, 0).reshape(-1, n).numpy()


def _norm01(arr: np.ndarray) -> np.ndarray:
    """Min-max normalise a 2-D image to [0, 1]."""
    lo, hi = arr.min(), arr.max()
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


# --- PCA -------------------------------------------------------------------

def generate_pca_targets(
    cube: torch.Tensor, n_components: int = 3
) -> tuple[list[np.ndarray], np.ndarray]:
    """PCA on the spectral dimension.  PC1 ≈ overtext (dominant variance).

    Returns:
        components: list of n_components images, each (H, W) in [0, 1].
        explained_variance: 1-D array of explained variance ratios.
    """
    n_bands, H, W = cube.shape
    X = _to_2d(cube)

    pca = PCA(n_components=n_components)
    result = pca.fit_transform(X)

    components = []
    for i in range(n_components):
        img = result[:, i].reshape(H, W)
        components.append(_norm01(img))

    return components, pca.explained_variance_ratio_


# --- Spectral Quotient -----------------------------------------------------

def generate_quotient_target(
    cube: torch.Tensor, band_info: list[dict]
) -> np.ndarray | None:
    """IR / Blue quotient — exploits differential ink reflectance.

    Iron-gall ink (common in medieval manuscripts) appears darker in visible
    but nearly transparent in IR, so the quotient isolates the undertext.
    """
    blue_idx = find_band_index(band_info, *BLUE_WAVELENGTH_RANGE)
    ir_idx   = find_band_index(band_info, *IR_WAVELENGTH_RANGE)

    if blue_idx is None or ir_idx is None:
        return None

    blue = cube[blue_idx].numpy().astype(np.float64) + 1e-6
    ir   = cube[ir_idx].numpy().astype(np.float64) + 1e-6

    quotient = ir / blue

    # Percentile-clip for robustness, then normalise & invert
    p2, p98 = np.percentile(quotient, 2), np.percentile(quotient, 98)
    quotient = np.clip(quotient, p2, p98)
    quotient_norm = _norm01(quotient)

    # Invert so that text is dark on light background
    return (1.0 - quotient_norm).astype(np.float32)


# --- MNF (Minimum Noise Fraction) -----------------------------------------

def _estimate_noise_cov(X: np.ndarray) -> np.ndarray:
    """Estimate noise covariance using spatial differencing.

    For each pixel, the noise is estimated as the difference between
    adjacent pixels.  This is a standard approach in remote sensing.
    """
    # Shift-difference noise estimate
    diff = X[1:] - X[:-1]
    return np.cov(diff, rowvar=False) / 2.0


def generate_mnf_target(cube: torch.Tensor, n_components: int = 5) -> list[np.ndarray]:
    """Minimum Noise Fraction transform.

    MNF is a noise-adjusted PCA that maximises signal-to-noise ratio.
    The LAST components often contain faint signals (like undertext)
    that standard PCA misses because they have low variance but high SNR.

    Returns:
        List of n_components MNF images, each (H, W) in [0, 1].
        Index 0 = highest SNR component.
    """
    n_bands, H, W = cube.shape
    X = _to_2d(cube)  # (N_pixels, n_bands)

    # Step 1: Estimate noise covariance
    noise_cov = _estimate_noise_cov(X)

    # Small regularisation for numerical stability
    noise_cov += np.eye(n_bands) * 1e-8

    # Step 2: Whiten the data with respect to noise
    # Eigen-decomposition of noise covariance
    eigvals_n, eigvecs_n = np.linalg.eigh(noise_cov)
    eigvals_n = np.maximum(eigvals_n, 1e-10)

    # Noise-whitening transform
    D_inv_sqrt = np.diag(1.0 / np.sqrt(eigvals_n))
    noise_whiten = eigvecs_n @ D_inv_sqrt @ eigvecs_n.T

    X_whitened = X @ noise_whiten

    # Step 3: Standard PCA on noise-whitened data
    cov_whitened = np.cov(X_whitened, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov_whitened)

    # Sort by descending eigenvalue (highest SNR first)
    idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, idx]

    # Transform
    transform = noise_whiten @ eigvecs[:, :n_components]
    mnf_result = X @ transform

    components = []
    for i in range(n_components):
        img = mnf_result[:, i].reshape(H, W)
        components.append(_norm01(img))

    return components


# --- RX Anomaly Detection --------------------------------------------------

def generate_rx_anomaly(cube: torch.Tensor) -> np.ndarray:
    """Reed-Xiaoli anomaly detection.

    Computes the Mahalanobis distance of each pixel from the global
    spectral mean — pixels that deviate (like faint undertext) produce
    high anomaly scores.

    Returns:
        RX anomaly map (H, W) in [0, 1].
    """
    n_bands, H, W = cube.shape
    X = _to_2d(cube)  # (N, B)

    mu = X.mean(axis=0)
    X_centered = X - mu

    # Covariance + regularisation
    cov = np.cov(X_centered, rowvar=False)
    cov += np.eye(n_bands) * 1e-8

    # Inverse covariance
    cov_inv = np.linalg.inv(cov)

    # Mahalanobis distance: d(x) = (x-μ)ᵀ Σ⁻¹ (x-μ)
    # Efficient vectorised computation
    rx_scores = np.sum(X_centered @ cov_inv * X_centered, axis=1)
    rx_map = rx_scores.reshape(H, W)

    return _norm01(rx_map)


# ============================================================================
# COMPOSITE UNDERTEXT TARGET
# ============================================================================

def generate_composite_undertext(
    quotient: np.ndarray | None,
    mnf_components: list[np.ndarray],
    rx_map: np.ndarray,
) -> np.ndarray:
    """Blend multiple undertext signals into one optimal target.

    Weighting:
        - Quotient: 0.50 (most reliable for iron-gall ink)
        - Best MNF:  0.30 (captures faint signals PCA misses)
        - RX anomaly: 0.20 (highlights statistical outliers = hidden text)
    """
    # Pick the MNF component with the most "text-like" content
    # Heuristic: the one with highest standard deviation in the mid-range
    if mnf_components:
        std_scores = [c.std() for c in mnf_components]
        best_mnf = mnf_components[np.argmax(std_scores)]
    else:
        best_mnf = np.zeros_like(rx_map)

    if quotient is not None:
        composite = 0.50 * quotient + 0.30 * best_mnf + 0.20 * rx_map
    else:
        # Fallback if quotient unavailable
        composite = 0.60 * best_mnf + 0.40 * rx_map

    return _norm01(composite)


# ============================================================================
# MAIN: GENERATE TARGETS FOR ALL FOLIOS
# ============================================================================

def process_folio(
    folio_name: str,
    data_root: str,
    output_dir: str,
    skip_existing: bool = False,
    use_mnf: bool = True,
    use_rx: bool = True,
) -> bool:
    """Generate all targets for a single folio.

    Returns True on success, False on failure/skip.
    """
    folio_path = os.path.join(data_root, folio_name)
    folio_out = os.path.join(output_dir, folio_name)

    if skip_existing and os.path.isfile(os.path.join(folio_out, "PC1.tif")):
        return True  # Already done

    # Load cube at native resolution
    cube, band_info = load_msi_cube(folio_path, verbose=False)
    if cube is None:
        print(f"  ⚠ {folio_name}: No valid bands, skipping")
        return False

    n_bands, H, W = cube.shape
    os.makedirs(folio_out, exist_ok=True)

    # --- PCA ---
    pca_components, var_ratios = generate_pca_targets(cube, n_components=3)
    for i, (pc, vr) in enumerate(zip(pca_components, var_ratios)):
        imwrite(os.path.join(folio_out, f"PC{i+1}.tif"), pc)
    print(f"  ✓ PCA: PC1 var={var_ratios[0]*100:.1f}%")

    # --- Quotient ---
    quotient = generate_quotient_target(cube, band_info)
    if quotient is not None:
        imwrite(os.path.join(folio_out, "Quotient.tif"), quotient)
        print(f"  ✓ Quotient saved")
    else:
        print(f"  ⚠ Quotient: Blue/IR bands not found")

    # --- MNF ---
    mnf_components = []
    if use_mnf:
        try:
            mnf_components = generate_mnf_target(cube, n_components=5)
            for i, mc in enumerate(mnf_components):
                imwrite(os.path.join(folio_out, f"MNF{i+1}.tif"), mc)
            print(f"  ✓ MNF: {len(mnf_components)} components saved")
        except Exception as e:
            print(f"  ⚠ MNF failed: {e}")

    # --- RX Anomaly ---
    rx_map = np.zeros((H, W), dtype=np.float32)
    if use_rx:
        try:
            rx_map = generate_rx_anomaly(cube)
            imwrite(os.path.join(folio_out, "RX_anomaly.tif"), rx_map)
            print(f"  ✓ RX anomaly saved")
        except Exception as e:
            print(f"  ⚠ RX failed: {e}")

    # --- Composite undertext ---
    composite = generate_composite_undertext(quotient, mnf_components, rx_map)
    imwrite(os.path.join(folio_out, "Undertext_composite.tif"), composite)
    print(f"  ✓ Composite undertext saved")

    # --- Visualisation ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    axes[0, 0].imshow(pca_components[0], cmap="gray")
    axes[0, 0].set_title(f"PC1 (Overtext)\nVar: {var_ratios[0]*100:.1f}%")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(pca_components[1], cmap="gray")
    axes[0, 1].set_title(f"PC2\nVar: {var_ratios[1]*100:.1f}%")
    axes[0, 1].axis("off")

    if quotient is not None:
        axes[0, 2].imshow(quotient, cmap="gray")
        axes[0, 2].set_title("Quotient (IR/Blue)")
    else:
        axes[0, 2].text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=20)
    axes[0, 2].axis("off")

    if mnf_components:
        axes[1, 0].imshow(mnf_components[0], cmap="gray")
        axes[1, 0].set_title("MNF Component 1")
    else:
        axes[1, 0].text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=20)
    axes[1, 0].axis("off")

    axes[1, 1].imshow(rx_map, cmap="hot")
    axes[1, 1].set_title("RX Anomaly")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(composite, cmap="gray")
    axes[1, 2].set_title("Composite Undertext")
    axes[1, 2].axis("off")

    plt.suptitle(folio_name, fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(folio_out, "targets_visualization.png"), dpi=150, bbox_inches="tight")
    plt.close()

    return True


def main():
    parser = argparse.ArgumentParser(description="ChronoScribe V3 — Target Generation")
    parser.add_argument("--data-root", default=DATA_ROOT, help="Dataset root")
    parser.add_argument("--output-dir", default=TARGETS_DIR, help="Output directory")
    parser.add_argument("--folio", default=None, help="Process single folio only")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already-generated")
    parser.add_argument("--no-mnf", action="store_true", help="Skip MNF (faster)")
    parser.add_argument("--no-rx", action="store_true", help="Skip RX anomaly (faster)")
    args = parser.parse_args()

    print("=" * 70)
    print("CHRONOSCRIBE V3 — TARGET GENERATION")
    print("=" * 70)
    print(f"  Data Root:  {args.data_root}")
    print(f"  Output:     {args.output_dir}")
    print(f"  MNF:        {'disabled' if args.no_mnf else 'enabled'}")
    print(f"  RX Anomaly: {'disabled' if args.no_rx else 'enabled'}")
    print("=" * 70)

    if args.folio:
        folios = [args.folio]
    else:
        folios = get_all_folios(args.data_root)

    print(f"\nProcessing {len(folios)} folios...\n")
    os.makedirs(args.output_dir, exist_ok=True)

    success, fail = 0, []
    for folio in tqdm(folios, desc="Generating targets"):
        print(f"\n--- {folio} ---")
        try:
            ok = process_folio(
                folio, args.data_root, args.output_dir,
                skip_existing=args.skip_existing,
                use_mnf=not args.no_mnf,
                use_rx=not args.no_rx,
            )
            if ok:
                success += 1
            else:
                fail.append(folio)
        except Exception as e:
            print(f"  ❌ {folio}: {e}")
            fail.append(folio)

    print("\n" + "=" * 70)
    print(f"✓ Processed: {success}/{len(folios)} folios")
    if fail:
        print(f"✗ Failed: {fail}")
    print(f"Targets saved to: {args.output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
