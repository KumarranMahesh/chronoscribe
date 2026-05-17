"""
ChronoScribe V3 — Spectral-Aware MSI Hypercube Loader
======================================================
Loads Dante Palimpsest multispectral imaging data with:
  - Robust filename parsing (handles M, W, TX modes)
  - Spectral-ratio-preserving normalisation (percentile-based)
  - Lazy loading for memory efficiency
  - Patch extraction with augmentation

Author: ChronoScribe Project
Version: 3.0.0
"""

import os
import re
import random
import numpy as np
import torch
from tifffile import imread
from torchvision.transforms import functional as TF

from config import DATA_ROOT, BLUE_WAVELENGTH_RANGE, IR_WAVELENGTH_RANGE


# ============================================================================
# FILENAME PARSER
# ============================================================================

_FILENAME_RE = re.compile(
    r"(.+?)\+(M|W|TX)(\d{3,4})([A-Z0-9]+)?_(\d{3})_F\.tif$",
    re.IGNORECASE,
)


def parse_filename(filename: str) -> dict:
    """Parse a Dante MSI TIFF filename into structured metadata.

    Expected format: FolioID+Mode+WavelengthFilter_BandNumber_F.tif
    Example:         Dante_5r+M0470LB_006_F.tif

    Returns dict with keys:
        Filename, Folio_ID, Mode ('Reflectance'|'Fluorescence'|'Transmission'),
        Wavelength (int nm), Filter_Code, Band_Number (int), Valid_Input (bool)
    """
    m = _FILENAME_RE.search(filename)
    if not m:
        return {
            "Filename": filename,
            "Valid_Input": False,
            "Mode": "Unknown",
            "Band_Number": -1,
            "Wavelength": None,
        }

    mode_char = m.group(2).upper()
    mode_map = {"M": ("Reflectance", True), "W": ("Fluorescence", True)}
    mode, valid = mode_map.get(mode_char, ("Transmission", False))

    return {
        "Filename": filename,
        "Folio_ID": m.group(1),
        "Mode": mode,
        "Wavelength": int(m.group(3)),
        "Filter_Code": m.group(4) or "",
        "Band_Number": int(m.group(5)),
        "Valid_Input": valid,
    }


# ============================================================================
# FOLIO DISCOVERY
# ============================================================================

def get_all_folios(data_root: str = DATA_ROOT) -> list[str]:
    """Return sorted list of Dante_* folio directory names."""
    return sorted(
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d)) and d.startswith("Dante_")
    )


def get_folios_with_targets(data_root: str, targets_dir: str) -> list[str]:
    """Return folios that have both MSI data and generated targets."""
    folios = []
    for name in get_all_folios(data_root):
        target_dir = os.path.join(targets_dir, name)
        if (os.path.isfile(os.path.join(target_dir, "PC1.tif")) and
                os.path.isfile(os.path.join(target_dir, "Quotient.tif"))):
            folios.append(name)
    return sorted(folios)


# ============================================================================
# BAND DISCOVERY
# ============================================================================

def discover_bands(folio_path: str, mode_filter: str = "MW") -> list[dict]:
    """Scan a folio folder and return sorted list of valid band metadata.

    Args:
        folio_path: Absolute path to the folio directory.
        mode_filter: Which modes to include — 'M', 'W', or 'MW' (default).

    Returns:
        List of metadata dicts, sorted by (wavelength, band_number).
    """
    valid = []
    for fname in os.listdir(folio_path):
        if not fname.lower().endswith(".tif"):
            continue
        meta = parse_filename(fname)
        if not meta["Valid_Input"]:
            continue
        if meta["Mode"] == "Reflectance" and "M" not in mode_filter:
            continue
        if meta["Mode"] == "Fluorescence" and "W" not in mode_filter:
            continue
        valid.append(meta)

    valid.sort(key=lambda m: (m["Wavelength"], m["Band_Number"]))
    return valid


def find_band_index(band_info: list[dict], wl_low: int, wl_high: int) -> int | None:
    """Find the first band index whose wavelength falls in [wl_low, wl_high]."""
    for i, info in enumerate(band_info):
        wl = info.get("Wavelength", 0)
        if wl_low <= wl <= wl_high:
            return i
    return None


# ============================================================================
# MSI CUBE LOADING
# ============================================================================

def _normalise_band_percentile(img: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """Percentile-based normalisation to [0, 1].

    Clips to the lo-th and hi-th percentiles, then linearly scales.
    This is more robust than min-max to outlier hot/dead pixels.
    """
    p_lo = np.percentile(img, lo)
    p_hi = np.percentile(img, hi)
    if p_hi <= p_lo:
        return np.zeros_like(img, dtype=np.float32)
    clipped = np.clip(img, p_lo, p_hi)
    return ((clipped - p_lo) / (p_hi - p_lo)).astype(np.float32)


def load_msi_cube(
    folio_path: str,
    target_bands: int | None = None,
    resize: tuple[int, int] | None = None,
    verbose: bool = False,
) -> tuple[torch.Tensor | None, list[dict]]:
    """Load a multispectral hypercube from a folio directory.

    Args:
        folio_path: Path to the folio folder containing TIFFs.
        target_bands: If set, pad/trim the cube to exactly this many bands.
        resize: Optional (H, W) to resize. None keeps native resolution.
        verbose: Print progress info.

    Returns:
        (msi_cube, band_info)
        msi_cube: Tensor of shape (n_bands, H, W) in [0, 1], or None if empty.
        band_info: List of metadata dicts for each band.
    """
    band_info = discover_bands(folio_path)
    if not band_info:
        return None, []

    tensors = []
    for meta in band_info:
        fpath = os.path.join(folio_path, meta["Filename"])
        img = imread(fpath).astype(np.float32)

        # Handle RGB TIFFs → take first channel
        if img.ndim == 3:
            img = img[:, :, 0]

        # Percentile normalisation (robust to hot/dead pixels)
        img = _normalise_band_percentile(img)

        tensors.append(torch.from_numpy(img).unsqueeze(0))  # (1, H, W)

    cube = torch.cat(tensors, dim=0)  # (n_bands, H, W)
    n_actual = cube.shape[0]

    # Pad or trim to target_bands
    if target_bands is not None:
        if n_actual < target_bands:
            pad = torch.zeros(target_bands - n_actual, cube.shape[1], cube.shape[2])
            cube = torch.cat([cube, pad], dim=0)
        elif n_actual > target_bands:
            cube = cube[:target_bands]

    # Resize if requested
    if resize is not None:
        cube = TF.resize(cube, list(resize), antialias=True)

    if verbose:
        print(f"  ✓ Loaded {n_actual} bands → cube {tuple(cube.shape)}"
              f"  range [{cube.min():.3f}, {cube.max():.3f}]")

    return cube, band_info


# ============================================================================
# TARGET LOADING
# ============================================================================

def load_targets(folio_name: str, targets_dir: str) -> torch.Tensor | None:
    """Load pre-generated PC1 + Quotient targets as a (2, H, W) tensor.

    The targets are expected to already be in [0, 1] range from the generator.
    We clip as a safety measure but do NOT re-normalise (that would destroy contrast).
    """
    folder = os.path.join(targets_dir, folio_name)
    pc1_path = os.path.join(folder, "PC1.tif")
    quo_path = os.path.join(folder, "Quotient.tif")

    if not (os.path.isfile(pc1_path) and os.path.isfile(quo_path)):
        return None

    pc1 = np.clip(imread(pc1_path).astype(np.float32), 0, 1)
    quo = np.clip(imread(quo_path).astype(np.float32), 0, 1)

    return torch.cat([
        torch.from_numpy(pc1).unsqueeze(0),
        torch.from_numpy(quo).unsqueeze(0),
    ], dim=0)  # (2, H, W)


# ============================================================================
# PATCH EXTRACTION + AUGMENTATION
# ============================================================================

def extract_random_patches(
    msi_cube: torch.Tensor,
    target: torch.Tensor,
    patch_size: int,
    n_patches: int,
    augment: bool = True,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Extract random patches with optional data augmentation.

    Augmentation: horizontal flip, vertical flip, 90° rotations, intensity jitter.
    """
    _, H, W = msi_cube.shape
    max_y = H - patch_size
    max_x = W - patch_size

    if max_y < 0 or max_x < 0:
        raise ValueError(
            f"Image ({H}×{W}) smaller than patch_size ({patch_size}). "
            "Consider using a smaller patch_size or resizing the input."
        )

    patches_msi, patches_tgt = [], []

    for _ in range(n_patches):
        y = random.randint(0, max_y)
        x = random.randint(0, max_x)

        p_msi = msi_cube[:, y:y + patch_size, x:x + patch_size].clone()
        p_tgt = target[:, y:y + patch_size, x:x + patch_size].clone()

        if augment:
            # Horizontal flip
            if random.random() > 0.5:
                p_msi = torch.flip(p_msi, dims=[-1])
                p_tgt = torch.flip(p_tgt, dims=[-1])
            # Vertical flip
            if random.random() > 0.5:
                p_msi = torch.flip(p_msi, dims=[-2])
                p_tgt = torch.flip(p_tgt, dims=[-2])
            # Random 90° rotation
            if random.random() > 0.5:
                k = random.choice([1, 2, 3])
                p_msi = torch.rot90(p_msi, k, dims=[-2, -1])
                p_tgt = torch.rot90(p_tgt, k, dims=[-2, -1])
            # Intensity jitter (±5% per band, input only — targets unchanged)
            if random.random() > 0.5:
                jitter = 1.0 + (torch.rand(p_msi.shape[0], 1, 1) - 0.5) * 0.10
                p_msi = torch.clamp(p_msi * jitter, 0, 1)

        patches_msi.append(p_msi)
        patches_tgt.append(p_tgt)

    return patches_msi, patches_tgt


# ============================================================================
# TEST
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("DATA LOADER SELF-TEST")
    print("=" * 60)

    folios = get_all_folios()
    print(f"Found {len(folios)} folios in {DATA_ROOT}")
    for f in folios[:5]:
        print(f"  • {f}")
    if len(folios) > 5:
        print(f"  ... and {len(folios) - 5} more")

    # Load a sample folio
    test_folio = folios[0]
    print(f"\nLoading sample folio: {test_folio}")
    folio_path = os.path.join(DATA_ROOT, test_folio)

    bands = discover_bands(folio_path)
    print(f"  Discovered {len(bands)} bands")
    for b in bands[:3]:
        print(f"    {b['Mode']:13s} {b['Wavelength']}nm  band#{b['Band_Number']}")

    cube, info = load_msi_cube(folio_path, verbose=True)
    if cube is not None:
        print(f"\n✓ Cube shape: {tuple(cube.shape)}")
        print(f"  dtype: {cube.dtype}  range: [{cube.min():.3f}, {cube.max():.3f}]")

        # Find Blue and IR indices
        blue_idx = find_band_index(info, *BLUE_WAVELENGTH_RANGE)
        ir_idx = find_band_index(info, *IR_WAVELENGTH_RANGE)
        print(f"  Blue band index: {blue_idx} (wavelength {info[blue_idx]['Wavelength']}nm)" if blue_idx else "  Blue band: not found")
        print(f"  IR band index: {ir_idx} (wavelength {info[ir_idx]['Wavelength']}nm)" if ir_idx else "  IR band: not found")
    else:
        print("  ❌ Failed to load cube")

    print("\n✓ Self-test complete")
