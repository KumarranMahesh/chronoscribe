import os
from metadata_parser import parse_dante_filename

# ============================================================================
# CONFIGURATION - UPDATE THESE PATHS
# ============================================================================
DATA_ROOT = r"C:\Dante Palimpsest for Kumarran"
FOLIO = "Dante_5r"


def validate_dataset():
    """Complete validation of your MSI dataset."""
    path = os.path.join(DATA_ROOT, FOLIO)
    
    print("="*70)
    print("CHRONOSCRIBE DATASET VALIDATION")
    print("="*70)
    print(f"\nDataset: {FOLIO}")
    print(f"Path: {path}")
    
    # Check folder exists
    if not os.path.exists(path):
        print("\n❌ ERROR: Folder not found!")
        return False
    
    print("✓ Folder exists")
    
    # Get all files
    all_files = os.listdir(path)
    tif_files = [f for f in all_files if f.lower().endswith('.tif')]
    
    print(f"\nTotal files in folder: {len(all_files)}")
    print(f"TIFF files found: {len(tif_files)}")
    
    if len(tif_files) == 0:
        print("\n❌ ERROR: No TIFF files found!")
        return False
    
    # Parse all files
    print("\n" + "="*70)
    print("PARSING ALL FILES")
    print("="*70)
    
    valid_files = []
    invalid_files = []
    
    for filename in sorted(tif_files):
        metadata = parse_dante_filename(filename)
        if metadata['Valid_Input']:
            valid_files.append(metadata)
        else:
            invalid_files.append(metadata)
    
    # Display results
    print(f"\n{'Filename':<55} {'Mode':<15} {'λ (nm)':<8} {'Band'}")
    print("-"*90)
    
    # Show first 10 valid files
    for meta in valid_files[:10]:
        wavelength = meta.get('Wavelength', 'N/A')
        filter_code = meta.get('Filter_Code', '')
        mode_display = f"{meta['Mode'][:6]} {filter_code}".strip()
        print(f"{meta['Filename']:<55} {mode_display:<15} {wavelength:<8} #{meta['Band_Number']:03d}")
    
    if len(valid_files) > 10:
        print(f"\n... and {len(valid_files) - 10} more valid files")
    
    # Show invalid files if any
    if invalid_files:
        print(f"\n⚠ Invalid/Excluded Files: {len(invalid_files)}")
        for meta in invalid_files:
            print(f"  • {meta['Filename']} ({meta['Mode']})")
    
    # Summary
    print("\n" + "="*70)
    print("VALIDATION SUMMARY")
    print("="*70)
    
    # Count by mode
    reflectance = [m for m in valid_files if m['Mode'] == 'Reflectance']
    fluorescence = [m for m in valid_files if m['Mode'] == 'Fluorescence']
    
    print(f"\n✓ Valid Reflectance (M) bands:  {len(reflectance)}")
    print(f"✓ Valid Fluorescence (W) bands: {len(fluorescence)}")
    print(f"━"*40)
    print(f"✓ TOTAL VALID BANDS:            {len(valid_files)}")
    
    if invalid_files:
        print(f"\n❌ Excluded/Invalid files:      {len(invalid_files)}")
    
    # Wavelength range
    if valid_files:
        wavelengths = [m['Wavelength'] for m in valid_files if m['Wavelength']]
        if wavelengths:
            print(f"\nSpectral Coverage:")
            print(f"  Min wavelength: {min(wavelengths)} nm")
            print(f"  Max wavelength: {max(wavelengths)} nm")
            print(f"  Range: {max(wavelengths) - min(wavelengths)} nm")
    
    # Final verdict
    print("\n" + "="*70)
    print("DIAGNOSIS")
    print("="*70)
    
    if len(valid_files) == 0:
        print("❌ CRITICAL: No valid files found!")
        print("\nPlease check:")
        print("1. File naming matches pattern: FolioID+Mode+Wavelength_Band_F.tif")
        print("2. Files are not corrupted")
        return False
    
    elif len(valid_files) < 20:
        print(f"⚠ WARNING: Only {len(valid_files)} valid bands found")
        print("Expected: 30-45 bands for full MSI coverage")
        print("\nThis may still work, but results might be limited.")
        return True
    
    else:
        print(f"✅ EXCELLENT: {len(valid_files)} valid bands found!")
        print("\nYour dataset is ready for processing!")
        print("\n📋 Next Steps:")
        print("1. Run: python dante_loader.py")
        print("2. Run: python generate_pca.py")
        print("3. Run: python train_dante_separation.py")
        return True
    
    print("="*70)


if __name__ == "__main__":
    try:
        success = validate_dataset()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        exit(1)