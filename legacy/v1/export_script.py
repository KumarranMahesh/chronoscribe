import torch
import numpy as np
from PIL import Image
from tifffile import imread
import os

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_ROOT = r"C:\Dante Palimpsest for Kumarran"
FOLIO_NAME = "Dante_5r"

# Paths to export
EXPORTS = {
    "Target_PCA": f"data/derived_targets/{FOLIO_NAME}_PC1.tif",
    "Prediction_UNet": "results/separation_prediction.tif",
    # Optional: Add more if you generated them
    # "Target_PC2": f"data/derived_targets/{FOLIO_NAME}_PC2.tif",
    # "Target_Quotient": f"data/derived_targets/{FOLIO_NAME}_Quotient.tif",
}

OUTPUT_DIR = "high_quality_exports"


def export_to_jpeg(image_data, filename, quality=95):
    """
    Exports image data as high-quality JPEG.
    
    Args:
        image_data: numpy array or torch tensor
        filename: output filename
        quality: JPEG quality (0-100)
    """
    # Convert tensor to numpy if needed
    if isinstance(image_data, torch.Tensor):
        image_data = image_data.detach().cpu().numpy().squeeze()
    
    # Ensure 2D
    if image_data.ndim > 2:
        image_data = image_data.squeeze()
    
    # Normalize to 0-255
    img_min, img_max = image_data.min(), image_data.max()
    if img_max > img_min:
        rescaled = (255 * (image_data - img_min) / (img_max - img_min)).astype(np.uint8)
    else:
        rescaled = np.zeros_like(image_data, dtype=np.uint8)
    
    # Save with PIL
    img = Image.fromarray(rescaled, mode='L')  # 'L' = grayscale
    output_path = os.path.join(OUTPUT_DIR, filename)
    img.save(output_path, quality=quality, subsampling=0)
    
    return output_path


def export_to_png(image_data, filename):
    """
    Exports image data as lossless PNG.
    
    Args:
        image_data: numpy array or torch tensor
        filename: output filename
    """
    # Convert tensor to numpy if needed
    if isinstance(image_data, torch.Tensor):
        image_data = image_data.detach().cpu().numpy().squeeze()
    
    # Ensure 2D
    if image_data.ndim > 2:
        image_data = image_data.squeeze()
    
    # Normalize to 0-255
    img_min, img_max = image_data.min(), image_data.max()
    if img_max > img_min:
        rescaled = (255 * (image_data - img_min) / (img_max - img_min)).astype(np.uint8)
    else:
        rescaled = np.zeros_like(image_data, dtype=np.uint8)
    
    # Save with PIL
    img = Image.fromarray(rescaled, mode='L')
    output_path = os.path.join(OUTPUT_DIR, filename)
    img.save(output_path, compress_level=6)
    
    return output_path


def main():
    """Export all results to high-quality formats."""
    print("="*70)
    print("CHRONOSCRIBE HIGH-QUALITY EXPORT")
    print("="*70)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\nOutput directory: {OUTPUT_DIR}/")
    
    # Export each file
    print("\nExporting files...")
    print("-"*70)
    
    exported_count = 0
    for name, path in EXPORTS.items():
        if not os.path.exists(path):
            print(f"⚠ Skipping {name}: File not found")
            print(f"  Path: {path}")
            continue
        
        try:
            # Load the image
            if path.endswith('.tif') or path.endswith('.tiff'):
                data = imread(path)
            elif path.endswith('.png'):
                data = np.array(Image.open(path).convert('L'))
            else:
                print(f"⚠ Skipping {name}: Unsupported format")
                continue
            
            # Export as JPEG (for quick viewing)
            jpeg_name = f"{FOLIO_NAME}_{name}.jpg"
            jpeg_path = export_to_jpeg(data, jpeg_name, quality=95)
            print(f"✓ {name} -> {jpeg_name}")
            
            # Export as PNG (lossless)
            png_name = f"{FOLIO_NAME}_{name}.png"
            png_path = export_to_png(data, png_name)
            print(f"✓ {name} -> {png_name}")
            
            exported_count += 1
            
        except Exception as e:
            print(f"❌ Error exporting {name}: {e}")
    
    print("-"*70)
    print(f"\n✓ Successfully exported {exported_count} file(s)")
    print(f"✓ Location: {os.path.abspath(OUTPUT_DIR)}/")
    
    # Summary
    print("\n" + "="*70)
    print("EXPORT SUMMARY")
    print("="*70)
    print("\nExported Files:")
    
    if os.path.exists(OUTPUT_DIR):
        files = sorted(os.listdir(OUTPUT_DIR))
        for f in files:
            size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
            size_mb = size / (1024 * 1024)
            print(f"  • {f} ({size_mb:.2f} MB)")
    
    print("\n" + "="*70)
    print("COMPLETE!")
    print("="*70)
    print("\nThese files are ready for:")
    print("  • Publication")
    print("  • Paleographic analysis")
    print("  • Archival storage")
    print("  • Further image processing")
    print("="*70)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure you've run train_dante_separation.py first")
        print("2. Check that EXPORTS paths point to existing files")
        print("3. Verify Pillow (PIL) is installed: pip install Pillow")
        raise