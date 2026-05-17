import torch
import numpy as np
import matplotlib.pyplot as plt
from dante_loader import DanteMSIDataset
from sklearn.decomposition import PCA
import os
import tifffile

# ============================================================================
# CONFIGURATION - CHANGE THESE FOR YOUR SETUP
# ============================================================================
DATA_ROOT = r"C:\Dante Palimpsest for Kumarran"
FOLIO_NAME = "Dante_5r"
IMG_SIZE = (1024, 1024)  # Higher resolution for better text visibility
N_COMPONENTS = 3  # Generate PC1, PC2, PC3

def generate_pca_targets():
    """
    Generates PCA-based separation targets from MSI cube.
    PCA finds principal components that often separate text layers.
    """
    print("="*70)
    print("GENERATING PCA TARGETS FOR TEXT SEPARATION")
    print("="*70)
    
    # Load MSI data
    print(f"\nLoading folio: {FOLIO_NAME}")
    dataset = DanteMSIDataset(DATA_ROOT, FOLIO_NAME, img_size=IMG_SIZE)
    
    cube = dataset.load_cube()  # Shape: (n_bands, H, W)
    
    print(f"✓ Loaded cube shape: {cube.shape}")
    
    # Reshape for PCA: (H*W, n_bands)
    # PCA expects samples as rows, features as columns
    n_bands, height, width = cube.shape
    cube_reshaped = cube.permute(1, 2, 0).reshape(-1, n_bands).numpy()
    
    print(f"\nReshaped for PCA: {cube_reshaped.shape}")
    print(f"  (Each of {height*width} pixels has {n_bands} spectral features)")
    
    # Perform PCA
    print(f"\nComputing {N_COMPONENTS} principal components...")
    pca = PCA(n_components=N_COMPONENTS)
    pca_result = pca.fit_transform(cube_reshaped)
    
    # Display explained variance
    print("\nExplained Variance by Component:")
    for i, var in enumerate(pca.explained_variance_ratio_):
        print(f"  PC{i+1}: {var*100:.2f}%")
    print(f"  Total: {sum(pca.explained_variance_ratio_)*100:.2f}%")
    
    # Create output directory
    output_dir = "data/derived_targets"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save and visualize each component
    fig, axes = plt.subplots(1, N_COMPONENTS, figsize=(6*N_COMPONENTS, 6))
    if N_COMPONENTS == 1:
        axes = [axes]
    
    for i in range(N_COMPONENTS):
        # Reshape back to image
        pc_image = pca_result[:, i].reshape(height, width)
        
        # Normalize to [0, 1]
        pc_min, pc_max = pc_image.min(), pc_image.max()
        pc_normalized = (pc_image - pc_min) / (pc_max - pc_min)
        
        # Save as 32-bit float TIFF (preserves precision)
        save_path = os.path.join(output_dir, f"{FOLIO_NAME}_PC{i+1}.tif")
        tifffile.imwrite(save_path, pc_normalized.astype(np.float32))
        print(f"\n✓ Saved: {save_path}")
        
        # Visualize
        axes[i].imshow(pc_normalized, cmap='gray', vmin=0, vmax=1)
        axes[i].set_title(
            f"PC{i+1}\nVariance: {pca.explained_variance_ratio_[i]*100:.1f}%",
            fontsize=14
        )
        axes[i].axis('off')
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f"{FOLIO_NAME}_PCA_Components.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved: {plot_path}")
    plt.show()
    
    # Guidance for user
    print("\n" + "="*70)
    print("NEXT STEPS:")
    print("="*70)
    print("1. Examine the generated images to identify which PC shows text best")
    print("   - Usually PC1 or PC2 will show the clearest text separation")
    print("   - Look for contrast between ink and parchment")
    print("\n2. Update train_dante_separation.py:")
    print(f"   TARGET_PATH = 'data/derived_targets/{FOLIO_NAME}_PC1.tif'")
    print("   (or PC2/PC3 if those look better)")
    print("\n3. Run: python train_dante_separation.py")
    print("="*70)


def generate_quotient_target():
    """
    Alternative target: Band ratio (IR/Blue).
    Sometimes works better than PCA for specific manuscripts.
    """
    print("\n" + "="*70)
    print("GENERATING QUOTIENT (BAND RATIO) TARGET")
    print("="*70)
    
    dataset = DanteMSIDataset(DATA_ROOT, FOLIO_NAME, img_size=IMG_SIZE)
    cube = dataset.load_cube()
    band_info = dataset.get_band_info()
    
    # Find blue and IR bands
    blue_idx = None
    ir_idx = None
    
    for i, info in enumerate(band_info):
        wavelength = info.get('Wavelength', 0)
        if 450 <= wavelength <= 490 and blue_idx is None:  # Blue
            blue_idx = i
        if 850 <= wavelength <= 950 and ir_idx is None:    # Near-IR
            ir_idx = i
    
    if blue_idx is None or ir_idx is None:
        print("⚠ Could not find suitable Blue and IR bands for quotient")
        print("  Skipping quotient target generation")
        return
    
    print(f"\nUsing bands:")
    print(f"  Blue: Band {blue_idx+1} ({band_info[blue_idx].get('Wavelength')}nm)")
    print(f"  IR:   Band {ir_idx+1} ({band_info[ir_idx].get('Wavelength')}nm)")
    
    # Extract bands and compute ratio
    blue_band = cube[blue_idx].numpy() + 1e-6  # Avoid division by zero
    ir_band = cube[ir_idx].numpy() + 1e-6
    
    quotient = ir_band / blue_band
    
    # Normalize and invert (so text is dark)
    quotient_norm = (quotient - quotient.min()) / (quotient.max() - quotient.min())
    quotient_inverted = 1.0 - quotient_norm
    
    # Save
    output_dir = "data/derived_targets"
    save_path = os.path.join(output_dir, f"{FOLIO_NAME}_Quotient.tif")
    tifffile.imwrite(save_path, quotient_inverted.astype(np.float32))
    print(f"\n✓ Saved: {save_path}")
    
    # Visualize
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(blue_band, cmap='gray')
    axes[0].set_title("Blue Band\n(Ink Absorbs)", fontsize=12)
    axes[0].axis('off')
    
    axes[1].imshow(ir_band, cmap='gray')
    axes[1].set_title("IR Band\n(Ink Transparent)", fontsize=12)
    axes[1].axis('off')
    
    axes[2].imshow(quotient_inverted, cmap='gray')
    axes[2].set_title("Quotient (IR/Blue)\nInverted", fontsize=12)
    axes[2].axis('off')
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f"{FOLIO_NAME}_Quotient_Comparison.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved: {plot_path}")
    plt.show()


if __name__ == "__main__":
    try:
        # Generate PCA targets (primary method)
        generate_pca_targets()
        
        # Generate quotient target (alternative method)
        print("\n")
        generate_quotient_target()
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("\nTroubleshooting:")
        print("1. Verify DATA_ROOT and FOLIO_NAME are correct")
        print("2. Ensure scikit-learn is installed: pip install scikit-learn")
        print("3. Check that dante_loader.py is working (run it standalone)")
        raise