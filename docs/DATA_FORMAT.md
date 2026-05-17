# Dataset Format Specification

This document describes the expected structure and naming conventions of the **Dante Palimpsest** multispectral imaging (MSI) dataset used by ChronoScribe.

> **Note**: The dataset is not included in this repository due to its size (~50 GB+) and licensing restrictions. Contact the project maintainer for access.

---

## Directory Structure

```
<DATA_ROOT>/
├── Dante_1r/
│   ├── Dante_1r+M0365UV_001_F.tif
│   ├── Dante_1r+M0450RB_005_F.tif
│   ├── Dante_1r+M0850IR_017_F.tif
│   ├── Dante_1r+W0365UV_020_F.tif
│   └── ...
├── Dante_3r/
├── Dante_5r/
├── Dante_004v_reshoot/
└── ...  (44 folio directories total)
```

Each folio directory contains 30–39 TIFF images, one per spectral band.

---

## Filename Convention

```
{Folio_ID}+{Mode}{Wavelength}{Filter}_{BandNumber}_F.tif
```

| Field | Format | Example | Description |
|-------|--------|---------|-------------|
| `Folio_ID` | `Dante_{id}` | `Dante_5r` | Manuscript page identifier |
| `Mode` | `M` / `W` / `TX` | `M` | Imaging mode |
| `Wavelength` | 3–4 digits | `0470` | Wavelength in nanometres |
| `Filter` | Alpha code | `LB`, `UV`, `IR` | Optical filter used |
| `BandNumber` | 3 digits | `006` | Sequential band index |
| Suffix | `_F.tif` | `_F.tif` | Fixed suffix |

### Imaging Modes

| Mode | Full Name | Valid Input | Purpose |
|------|-----------|-------------|---------|
| `M` | Reflectance | ✅ Yes | Surface ink visibility |
| `W` | Fluorescence | ✅ Yes | Ink chemical response |
| `TX` | Transmission | ❌ No | Excluded — poor quality |

---

## Spectral Bands

The dataset captures the manuscript at wavelengths ranging from **365 nm (UV)** to **1050 nm (IR)**:

| Band Group | Wavelength Range | Key Bands | Notes |
|------------|-----------------|-----------|-------|
| Ultraviolet | 365 nm | Band 1 | UV fluorescence |
| Blue | 450–490 nm | Bands 4–6 | Used for spectral quotient |
| Green–Red | 500–700 nm | Bands 7–14 | Visible spectrum |
| Near-IR | 850–950 nm | Bands 17–18 | Used for spectral quotient |
| SWIR | 1050 nm | Band 19 | Short-wave infrared |

### Key Band Pairs for Undertext Recovery

The **spectral quotient** (`IR / Blue`) exploits the differential reflectance of iron-gall ink:

- **Blue (~450 nm)**: Iron-gall ink appears **dark** (absorbs light)
- **IR (~850 nm)**: Iron-gall ink becomes **transparent** (transmits light)
- **Quotient**: Pixels where undertext exists produce high values; overtext and parchment roughly cancel out

---

## Image Format

| Property | Value |
|----------|-------|
| Format | TIFF (Tagged Image File Format) |
| Bit depth | 16-bit unsigned integer |
| Colour space | Grayscale (single channel) |
| Native resolution | ~7400 × 7400 pixels |
| File size | ~100 MB per band |

Some bands may be delivered as 3-channel RGB TIFFs. The loader automatically extracts the first channel in these cases.

---

## Folio Naming

Folios follow standard manuscript notation:

- `r` = **recto** (front of the page)
- `v` = **verso** (back of the page)
- Numbers may be zero-padded (e.g., `004v`) or not (e.g., `4v`)
- Some folios have a `_reshoot` suffix indicating re-captured data

Examples: `Dante_1r`, `Dante_5r`, `Dante_004v_reshoot`, `Dante_85r`
