import re

def parse_dante_filename(filename):
    """
    Robust parser for Dante MSI filenames.
    
    Expected format: FolioID+Mode+Wavelength[Filter]_BandNumber_F.tif
    Examples: 
        - Dante_5r+M0470LB_006_F.tif
        - Dante_004v_reshoot+M0470_001_F.tif
    
    Returns dict with parsed metadata and validity flag.
    """
    # Pattern breakdown:
    # (.+?) - Folio ID (lazy match)
    # \+ - Literal plus sign
    # (M|W|TX) - Mode: Reflectance, Fluorescence, or Transmission
    # (\d{3,4}) - Wavelength (3-4 digits)
    # ([A-Z0-9]+)? - Optional filter code (UV, LB, RB, etc.)
    # _(\d{3}) - Band number
    # _F\.tif$ - Standard suffix
    
    pattern = r"(.+?)\+(M|W|TX)(\d{3,4})([A-Z0-9]+)?_(\d{3})_F\.tif$"
    match = re.search(pattern, filename, re.IGNORECASE)
    
    if not match:
        return {
            "Filename": filename,
            "Valid_Input": False,
            "Mode": "Unknown",
            "Band_Number": -1,
            "Wavelength": None,
            "Filter_Code": None
        }

    folio_id = match.group(1)
    mode_str = match.group(2).upper()
    wavelength = int(match.group(3))
    filter_code = match.group(4) or ""
    band_number = int(match.group(5))
    
    # Classification logic
    # M = Reflectance (primary input - ALWAYS VALID)
    # W = Fluorescence (valid but often separate analysis)
    # TX = Transmission (excluded - poor quality per domain expert)
    
    if 'TX' in mode_str:
        mode = 'Transmission'
        valid_input = False
    elif 'M' == mode_str:
        mode = 'Reflectance'
        valid_input = True
    elif 'W' == mode_str:
        mode = 'Fluorescence'
        valid_input = True
    else:
        mode = 'Unknown'
        valid_input = False
    
    return {
        "Filename": filename,
        "Folio_ID": folio_id,
        "Mode": mode,
        "Wavelength": wavelength,
        "Filter_Code": filter_code,
        "Band_Number": band_number,
        "Valid_Input": valid_input
    }


# Test function
if __name__ == "__main__":
    test_files = [
        "Dante_5r+M0470LB_006_F.tif",
        "Dante_5r+M0365UV_001_F.tif",
        "Dante_004v_reshoot+M0470_001_F.tif",
        "Dante_5r+W0850_039_F.tif",
        "Dante_5r+TX1200_050_F.tif",
        "InvalidFile.tif"
    ]
    
    print("Testing Filename Parser:")
    print("-" * 80)
    for f in test_files:
        result = parse_dante_filename(f)
        print(f"\nFile: {f}")
        print(f"  Valid: {result['Valid_Input']}")
        print(f"  Mode: {result['Mode']}")
        print(f"  Wavelength: {result.get('Wavelength', 'N/A')}nm")
        print(f"  Filter: {result.get('Filter_Code', 'N/A')}")
        print(f"  Band: #{result.get('Band_Number', 'N/A')}")