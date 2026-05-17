"""
ChronoScribe V2 - Generate Targets for All Folios
==================================================

This script generates PCA (PC1 = Overtext) and Quotient (Undertext) targets 
for ALL folios in the Dante Palimpsest dataset.

Run this BEFORE train_v2_improved.py to create training targets.

Author: ChronoScribe Project
Version: 2.0.0
"""

import os
import re
import numpy as np
import torch
from tifffile import imread, imwrite
from torchvision.transforms import functional as TF
from sklearn.decomposition import PCA
from tqdm import tqdm
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_ROOT = r"C:\Dante Palimpsest for Kumarran"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "targets")
IMG_SIZE = (1024, 1024)  # High resolution for quality targets
N_PCA_COMPONENTS = 3


# ============================================================================
# FILENAME PARSER (copied for self-contained script)
# ============================================================================
def parse_dante_filename(filename):
    """Parse Dante MSI filenames."""
    pattern = r"(.+?)\+(M|W|TX)(\d{3,4})([A-Z0-9]+)?_(\d{3})_F\.tif$"
    match = re.search(pattern, filename, re.IGNORECASE)
    
    if not match:
        return {"Filename": filename, "Valid_Input": False, "Mode": "Unknown", 
                "Band_Number": -1, "Wavelength": None}
    
    mode_str = match.group(2).upper()
    if mode_str == 'M':
        mode, valid = 'Reflectance', True
    elif mode_str == 'W':
        mode, valid = 'Fluorescence', True
    else:
        mode, valid = 'Transmission', False
    
    return {
        "Filename": filename,
        "Mode": mode,
        "Wavelength": int(match.group(3)),
        "Band_Number": int(match.group(5)),
        "Valid_Input": valid
    }


def load_msi_cube(folio_path, img_size, verbose=False):
    """Load multispectral cube from a folio folder."""
    all_files = os.listdir(folio_path)
    valid_files = []
    
    for f in all_files:
        if not f.lower().endswith('.tif'):
            continue
        meta = parse_dante_filename(f)
        if meta['Valid_Input']:
            valid_files.append(meta)
    
    # Sort by wavelength, then band number
    valid_files.sort(key=lambda x: (x.get('Wavelength', 0), x['Band_Number']))
    
    if len(valid_files) == 0:
        return None, []
    
    tensor_list = []
    iterator = tqdm(valid_files, desc="  Loading bands", leave=False) if verbose else valid_files
    
    for meta in iterator:
        fpath = os.path.join(folio_path, meta['Filename'])
        img = imread(fpath).astype(np.float32)
        
        if img.ndim == 3:
            img = img[:, :, 0]
        
        # Min-max normalize
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        
        tensor = torch.from_numpy(img).unsqueeze(0)
        tensor_list.append(tensor)
    
    msi_cube = torch.cat(tensor_list, dim=0)
    msi_cube = TF.resize(msi_cube, img_size, antialias=True)
    
    return msi_cube, valid_files


def generate_pca_target(msi_cube, n_components=3):
    """Generate PCA components from MSI cube."""
    n_bands, height, width = msi_cube.shape
    cube_reshaped = msi_cube.permute(1, 2, 0).reshape(-1, n_bands).numpy()
    
    pca = PCA(n_components=n_components)
    pca_result = pca.fit_transform(cube_reshaped)
    
    components = []
    for i in range(n_components):
        pc_image = pca_result[:, i].reshape(height, width)
        # Normalize to [0, 1]
        pc_min, pc_max = pc_image.min(), pc_image.max()
        if pc_max > pc_min:
            pc_image = (pc_image - pc_min) / (pc_max - pc_min)
        components.append(pc_image.astype(np.float32))
    
    return components, pca.explained_variance_ratio_


def generate_quotient_target(msi_cube, band_info):
    """Generate IR/Blue quotient image."""
    blue_idx, ir_idx = None, None
    
    for i, info in enumerate(band_info):
        wavelength = info.get('Wavelength', 0)
        if 450 <= wavelength <= 490 and blue_idx is None:
            blue_idx = i
        if 850 <= wavelength <= 950 and ir_idx is None:
            ir_idx = i
    
    if blue_idx is None or ir_idx is None:
        return None
    
    blue_band = msi_cube[blue_idx].numpy() + 1e-6
    ir_band = msi_cube[ir_idx].numpy() + 1e-6
    
    quotient = ir_band / blue_band
    quotient_norm = (quotient - quotient.min()) / (quotient.max() - quotient.min())
    quotient_inverted = 1.0 - quotient_norm  # Invert so text is dark
    
    return quotient_inverted.astype(np.float32)


def get_all_folios(data_root):
    """Get list of all folio directories."""
    folios = []
    for item in os.listdir(data_root):
        item_path = os.path.join(data_root, item)
        if os.path.isdir(item_path) and item.startswith("Dante_"):
            folios.append(item)
    return sorted(folios)


def main():
    print("=" * 70)
    print("CHRONOSCRIBE V2 - GENERATE TARGETS FOR ALL FOLIOS")
    print("=" * 70)
    print(f"Data Root: {DATA_ROOT}")
    print(f"Output Dir: {OUTPUT_DIR}")
    print(f"Resolution: {IMG_SIZE}")
    print("=" * 70)
    
    # Get all folios
    folios = get_all_folios(DATA_ROOT)
    print(f"\nFound {len(folios)} folios:")
    for f in folios:
        print(f"  • {f}")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    successful = 0
    failed = []
    
    for folio_name in folios:
        print(f"\n{'='*50}")
        print(f"Processing: {folio_name}")
        print("=" * 50)
        
        folio_path = os.path.join(DATA_ROOT, folio_name)
        folio_output = os.path.join(OUTPUT_DIR, folio_name)
        try:
            # Load MSI cube
            print("  Loading MSI cube...")
            msi_cube, band_info = load_msi_cube(folio_path, IMG_SIZE, verbose=True)
            
            if msi_cube is None:
                print(f"  ⚠ No valid bands found, skipping")
                failed.append(folio_name)
                continue
            
            # Create output directory ONLY if data exists
            os.makedirs(folio_output, exist_ok=True)
            
            print(f"  ✓ Loaded {msi_cube.shape[0]} bands at {msi_cube.shape[1]}×{msi_cube.shape[2]}")
            
            # Generate PCA targets
            print("  Computing PCA components...")
            pca_components, variance_ratios = generate_pca_target(msi_cube, N_PCA_COMPONENTS)
            
            for i, (pc, var) in enumerate(zip(pca_components, variance_ratios)):
                pc_path = os.path.join(folio_output, f"PC{i+1}.tif")
                imwrite(pc_path, pc)
                print(f"    ✓ PC{i+1} saved (variance: {var*100:.1f}%)")
            
            # Generate Quotient target
            print("  Computing Quotient (IR/Blue)...")
            quotient = generate_quotient_target(msi_cube, band_info)
            
            if quotient is not None:
                quotient_path = os.path.join(folio_output, "Quotient.tif")
                imwrite(quotient_path, quotient)
                print(f"    ✓ Quotient saved")
            else:
                print(f"    ⚠ Could not find Blue/IR bands for quotient")
            
            # Create visualization
            fig, axes = plt.subplots(2, 2, figsize=(12, 12))
            
            axes[0, 0].imshow(pca_components[0], cmap='gray')
            axes[0, 0].set_title(f"PC1 (Overtext)\nVariance: {variance_ratios[0]*100:.1f}%")
            axes[0, 0].axis('off')
            
            axes[0, 1].imshow(pca_components[1], cmap='gray')
            axes[0, 1].set_title(f"PC2\nVariance: {variance_ratios[1]*100:.1f}%")
            axes[0, 1].axis('off')
            
            axes[1, 0].imshow(pca_components[2], cmap='gray')
            axes[1, 0].set_title(f"PC3\nVariance: {variance_ratios[2]*100:.1f}%")
            axes[1, 0].axis('off')
            
            if quotient is not None:
                axes[1, 1].imshow(quotient, cmap='gray')
                axes[1, 1].set_title("Quotient (Undertext)")
            else:
                axes[1, 1].text(0.5, 0.5, "Quotient\nNot Available", 
                               ha='center', va='center', fontsize=16)
            axes[1, 1].axis('off')
            
            plt.suptitle(folio_name, fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            viz_path = os.path.join(folio_output, "targets_visualization.png")
            plt.savefig(viz_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"    ✓ Visualization saved")
            
            successful += 1
            
        except Exception as e:
            print(f"  ❌ ERROR: {e}")
            failed.append(folio_name)
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"✓ Successfully processed: {successful}/{len(folios)} folios")
    
    if failed:
        print(f"✗ Failed: {len(failed)} folios")
        for f in failed:
            print(f"    • {f}")
    
    print(f"\nTargets saved to: {OUTPUT_DIR}")
    print("\nNext step: Run train_v2_improved.py to train the dual-head model")
    print("=" * 70)


if __name__ == "__main__":
    main()
