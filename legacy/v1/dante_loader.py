import os
import torch
import numpy as np
from tifffile import imread
from metadata_parser import parse_dante_filename 
from torchvision.transforms import functional as TF
from tqdm import tqdm
import matplotlib.pyplot as plt

class DanteMSIDataset(object):
    """
    Loader for Dante Palimpsest Multispectral Imaging data.
    Handles TIFF stack loading, normalization, and preprocessing.
    """
    
    def __init__(self, root_data_dir, folio_name, img_size=(512, 512), mode_filter='MW'):
        """
        Args:
            root_data_dir: Base directory containing folio folders
            folio_name: Specific folio folder (e.g., "Dante_004v_reshoot")
            img_size: Target resolution for model input
            mode_filter: 'M' for Reflectance only, 'MW' for both M and W
        """
        self.folio_path = os.path.join(root_data_dir, folio_name)
        self.img_size = img_size
        self.mode_filter = mode_filter
        
        if not os.path.exists(self.folio_path):
            raise FileNotFoundError(f"Folio folder not found: {self.folio_path}")
            
        self.band_files = self._get_valid_bands()
        
        if len(self.band_files) == 0:
            raise ValueError(
                f"No valid bands found in {self.folio_path}!\n"
                f"Check that .tif files match the expected naming pattern.\n"
                f"Run debug_setup.py to diagnose the issue."
            )
        
        print(f"✓ Loaded {len(self.band_files)} valid bands from {folio_name}")
        
    def _get_valid_bands(self):
        """Scans folder and returns sorted list of valid MSI files."""
        all_files = os.listdir(self.folio_path)
        valid_files = []
        
        for f in all_files:
            if not f.lower().endswith('.tif'):
                continue
                
            meta = parse_dante_filename(f)
            
            # Filter by mode and validity
            if meta['Valid_Input']:
                mode = meta['Mode']
                # Check if this mode should be included
                if mode == 'Reflectance' and 'M' in self.mode_filter:
                    valid_files.append(meta)
                elif mode == 'Fluorescence' and 'W' in self.mode_filter:
                    valid_files.append(meta)
        
        # Sort by wavelength first, then band number for consistent ordering
        valid_files.sort(key=lambda x: (x.get('Wavelength', 0), x['Band_Number']))
        
        return [x['Filename'] for x in valid_files]

    def _normalize_band(self, img_array):
        """
        Min-Max normalization to [0, 1] range.
        Critical for fixing 'dark data' visualization issues.
        """
        img_min = img_array.min()
        img_max = img_array.max()
        
        # Avoid division by zero for flat images
        if img_max == img_min:
            return np.zeros_like(img_array)
        
        return (img_array - img_min) / (img_max - img_min)

    def load_cube(self, verbose=True):
        """
        Loads multispectral cube with normalization.
        
        Returns:
            torch.Tensor: Shape (n_bands, H, W) with values in [0, 1]
        """
        tensor_list = []
        
        iterator = tqdm(self.band_files) if verbose else self.band_files
        if verbose:
            print(f"Loading {len(self.band_files)} bands...")
        
        for fname in iterator:
            fpath = os.path.join(self.folio_path, fname)
            
            # Load 16-bit TIFF
            img = imread(fpath).astype(np.float32)
            
            # Handle RGB TIFFs (use first channel)
            if img.ndim == 3:
                img = img[:, :, 0]
            
            # Normalize to [0, 1]
            img = self._normalize_band(img)
            
            # Convert to tensor (H, W) -> (1, H, W)
            tensor = torch.from_numpy(img).unsqueeze(0)
            tensor_list.append(tensor)
        
        # Stack into (n_bands, H, W)
        msi_cube = torch.cat(tensor_list, dim=0)
        
        # Resize to target dimensions
        msi_cube = TF.resize(msi_cube, self.img_size, antialias=True)
        
        if verbose:
            print(f"✓ Loaded cube shape: {msi_cube.shape}")
            print(f"  Value range: [{msi_cube.min():.3f}, {msi_cube.max():.3f}]")
        
        return msi_cube
    
    def get_band_info(self):
        """Returns metadata for all loaded bands."""
        return [parse_dante_filename(f) for f in self.band_files]


# --- TEST BLOCK ---
if __name__ == "__main__":
    # Import configuration
    try:
        from config import DATA_ROOT, FOLIO_NAME as TEST_FOLIO
        print(f"Using config.py: {TEST_FOLIO}")
    except ImportError:
        # Fallback if config.py doesn't exist
        DATA_ROOT = r"C:\Dante Palimpsest for Kumarran"
        TEST_FOLIO = "Dante_5r"
        print(f"⚠ config.py not found, using defaults: {TEST_FOLIO}")

    try:
        print("="*60)
        print("DANTE MSI LOADER TEST")
        print("="*60)
        
        # Initialize dataset
        dataset = DanteMSIDataset(DATA_ROOT, TEST_FOLIO, img_size=(512, 512))
        
        # Show band info
        print("\nBand Information:")
        band_info = dataset.get_band_info()
        for i, info in enumerate(band_info[:5]):  # Show first 5
            print(f"  Band {i+1}: {info['Mode']} @ {info.get('Wavelength', 'N/A')}nm")
        if len(band_info) > 5:
            print(f"  ... and {len(band_info)-5} more bands")
        
        # Load cube
        print("\nLoading MSI Cube...")
        cube = dataset.load_cube()
        
        print("\n" + "="*60)
        print("SUCCESS!")
        print("="*60)
        print(f"Cube Shape: {cube.shape}")
        print(f"Data Type: {cube.dtype}")
        print(f"Value Range: [{cube.min():.4f}, {cube.max():.4f}]")
        
        # Visualize first (UV) and last (IR) bands
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        axes[0].imshow(cube[0].numpy(), cmap='gray', vmin=0, vmax=1)
        axes[0].set_title(f"Band 1: UV Region\n(Normalized)")
        axes[0].axis('off')
        
        axes[1].imshow(cube[-1].numpy(), cmap='gray', vmin=0, vmax=1)
        axes[1].set_title(f"Band {cube.shape[0]}: IR Region\n(Normalized)")
        axes[1].axis('off')
        
        plt.tight_layout()
        
        # Save result
        os.makedirs("results", exist_ok=True)
        plt.savefig("results/loader_test.png", dpi=150, bbox_inches='tight')
        print(f"\nVisualization saved to: results/loader_test.png")
        plt.show()
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("\nTroubleshooting:")
        print("1. Verify DATA_ROOT path is correct")
        print("2. Check that TEST_FOLIO folder exists")
        print("3. Run debug_setup.py to validate file naming")
        raise