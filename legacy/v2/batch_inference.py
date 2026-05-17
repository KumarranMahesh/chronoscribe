"""
ChronoScribe V2 - Batch Inference for All Folios
=================================================

Run the trained Attention U-Net model on ALL folios to generate
overtext and undertext layer separation outputs.

Author: ChronoScribe Project
Version: 2.1.0
"""

import os
import re
import torch
import numpy as np
from tifffile import imread, imwrite
from torchvision.transforms import functional as TF
from tqdm import tqdm
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_ROOT = r"C:\Dante Palimpsest for Kumarran"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(SCRIPT_DIR, "checkpoints_v2", "attention_unet_best.pth")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "batch_results_v2")

PATCH_SIZE = 256
PATCH_STRIDE = 32  # Smaller stride for smoother, artifact-free output
FULL_RES = (1024, 1024)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# MODEL DEFINITION (must match training)
# ============================================================================

import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class AttentionUNet(nn.Module):
    def __init__(self, n_spectral_bands, n_output_channels=2):
        super().__init__()
        
        self.inc = DoubleConv(n_spectral_bands, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))
        
        self.up1 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.att1 = AttentionGate(F_g=512, F_l=512, F_int=256)
        self.conv1 = DoubleConv(1024, 512)
        
        self.up2 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.att2 = AttentionGate(F_g=256, F_l=256, F_int=128)
        self.conv2 = DoubleConv(512, 256)
        
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.att3 = AttentionGate(F_g=128, F_l=128, F_int=64)
        self.conv3 = DoubleConv(256, 128)
        
        self.up4 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.att4 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.conv4 = DoubleConv(128, 64)
        
        self.outc = nn.Conv2d(64, n_output_channels, 1)
    
    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        d4 = self.up1(x5)
        x4 = self.att1(g=d4, x=x4)
        d4 = torch.cat([x4, d4], dim=1)
        d4 = self.conv1(d4)
        
        d3 = self.up2(d4)
        x3 = self.att2(g=d3, x=x3)
        d3 = torch.cat([x3, d3], dim=1)
        d3 = self.conv2(d3)
        
        d2 = self.up3(d3)
        x2 = self.att3(g=d2, x=x2)
        d2 = torch.cat([x2, d2], dim=1)
        d2 = self.conv3(d2)
        
        d1 = self.up4(d2)
        x1 = self.att4(g=d1, x=x1)
        d1 = torch.cat([x1, d1], dim=1)
        d1 = self.conv4(d1)
        
        return torch.sigmoid(self.outc(d1))


# ============================================================================
# FILENAME PARSER
# ============================================================================

def parse_dante_filename(filename):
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


# ============================================================================
# DATA LOADING
# ============================================================================

def normalize(arr):
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max > arr_min:
        return (arr - arr_min) / (arr_max - arr_min)
    return np.zeros_like(arr)


def load_msi_cube(folio_path, target_bands=39):
    """Load MSI cube from folio folder."""
    all_files = os.listdir(folio_path)
    valid_files = []
    
    for f in all_files:
        if not f.lower().endswith('.tif'):
            continue
        meta = parse_dante_filename(f)
        if meta['Valid_Input']:
            valid_files.append(meta)
    
    if len(valid_files) == 0:
        return None, 0
    
    valid_files.sort(key=lambda x: (x.get('Wavelength', 0), x['Band_Number']))
    
    tensor_list = []
    for meta in valid_files:
        fpath = os.path.join(folio_path, meta['Filename'])
        img = imread(fpath).astype(np.float32)
        if img.ndim == 3:
            img = img[:, :, 0]
        img = normalize(img)
        tensor_list.append(torch.from_numpy(img).unsqueeze(0))
    
    msi_cube = torch.cat(tensor_list, dim=0)
    n_bands = msi_cube.shape[0]
    
    # Pad or trim to target bands if necessary
    if n_bands < target_bands:
        # Pad with zeros
        padding = torch.zeros(target_bands - n_bands, msi_cube.shape[1], msi_cube.shape[2])
        msi_cube = torch.cat([msi_cube, padding], dim=0)
    elif n_bands > target_bands:
        # Trim
        msi_cube = msi_cube[:target_bands]
    
    # Resize to full resolution
    msi_cube = TF.resize(msi_cube, FULL_RES, antialias=True)
    
    return msi_cube, n_bands


# ============================================================================
# INFERENCE
# ============================================================================

def create_gaussian_window(size, sigma=None):
    """Create a 2D Gaussian window for smooth blending."""
    if sigma is None:
        sigma = size / 4.0  # Default sigma for smooth falloff
    
    # Create 1D Gaussian
    coords = torch.arange(size).float() - (size - 1) / 2
    gauss_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    
    # Create 2D Gaussian by outer product
    gauss_2d = gauss_1d.unsqueeze(1) * gauss_1d.unsqueeze(0)
    
    # Normalize to [0, 1] with minimum at edges
    gauss_2d = gauss_2d / gauss_2d.max()
    
    return gauss_2d


def infer_full_resolution(model, msi_cube, patch_size=256, stride=64, device='cuda'):
    """Run inference with overlapping patches using Gaussian blending for seamless output."""
    model.eval()
    
    _, H, W = msi_cube.shape
    n_output = 2
    
    output = torch.zeros(n_output, H, W, device=device)
    weight_sum = torch.zeros(1, H, W, device=device)
    
    # Create Gaussian blending window
    gaussian_window = create_gaussian_window(patch_size, sigma=patch_size / 3.5).to(device)
    
    with torch.no_grad():
        # Calculate positions to ensure full coverage including edges
        y_positions = list(range(0, H - patch_size + 1, stride))
        x_positions = list(range(0, W - patch_size + 1, stride))
        
        # Ensure we cover the right and bottom edges
        if y_positions[-1] + patch_size < H:
            y_positions.append(H - patch_size)
        if x_positions[-1] + patch_size < W:
            x_positions.append(W - patch_size)
        
        for y in y_positions:
            for x in x_positions:
                patch = msi_cube[:, y:y+patch_size, x:x+patch_size].unsqueeze(0).to(device)
                pred = model(patch).squeeze(0)
                
                # Apply Gaussian-weighted accumulation
                output[:, y:y+patch_size, x:x+patch_size] += pred * gaussian_window
                weight_sum[:, y:y+patch_size, x:x+patch_size] += gaussian_window
    
    # Normalize by weight sum
    output = output / weight_sum.clamp(min=1e-8)
    return output.cpu()


def get_all_folios(data_root):
    """Get list of all folio directories."""
    folios = []
    for item in os.listdir(data_root):
        item_path = os.path.join(data_root, item)
        if os.path.isdir(item_path) and item.startswith("Dante_"):
            folios.append(item)
    return sorted(folios)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("CHRONOSCRIBE V2 - BATCH INFERENCE FOR ALL FOLIOS")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Data Root: {DATA_ROOT}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Output Dir: {OUTPUT_DIR}")
    print("=" * 70)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load checkpoint
    print("\n[1/3] Loading trained model...")
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"❌ Checkpoint not found: {CHECKPOINT_PATH}")
        print("   Run train_v2_improved.py first!")
        return
    
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    n_spectral_bands = checkpoint.get('n_spectral_bands', 39)
    
    model = AttentionUNet(
        n_spectral_bands=n_spectral_bands,
        n_output_channels=2
    ).to(DEVICE)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"   ✓ Loaded model from epoch {checkpoint.get('epoch', '?')}")
    print(f"   ✓ Input bands: {n_spectral_bands}")
    print(f"   ✓ Best training loss: {checkpoint.get('loss', '?'):.6f}")
    
    # Get all folios
    print("\n[2/3] Finding all folios...")
    folios = get_all_folios(DATA_ROOT)
    print(f"   Found {len(folios)} folios")
    
    # Process each folio
    print("\n[3/3] Processing folios...")
    print("=" * 70)
    
    successful = 0
    failed = []
    
    for folio_name in tqdm(folios, desc="Processing folios"):
        try:
            folio_path = os.path.join(DATA_ROOT, folio_name)
            # Load MSI cube
            msi_cube, actual_bands = load_msi_cube(folio_path, target_bands=n_spectral_bands)
            
            if msi_cube is None:
                failed.append((folio_name, "No valid bands"))
                continue
            
            # Create output directory for valid folios only
            folio_output = os.path.join(OUTPUT_DIR, folio_name)
            os.makedirs(folio_output, exist_ok=True)
            
            # Run inference
            prediction = infer_full_resolution(
                model, msi_cube,
                patch_size=PATCH_SIZE,
                stride=PATCH_STRIDE,
                device=DEVICE
            )
            
            overtext = prediction[0].numpy()
            undertext = prediction[1].numpy()
            
            # Save outputs
            imwrite(os.path.join(folio_output, "overtext.tif"), overtext.astype(np.float32))
            imwrite(os.path.join(folio_output, "undertext.tif"), undertext.astype(np.float32))
            
            # Create visualization
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Sample input band
            mid_band = min(actual_bands // 2, msi_cube.shape[0] - 1)
            axes[0].imshow(msi_cube[mid_band].numpy(), cmap='gray', vmin=0, vmax=1)
            axes[0].set_title(f"Input (Band {mid_band})")
            axes[0].axis('off')
            
            axes[1].imshow(overtext, cmap='gray', vmin=0, vmax=1)
            axes[1].set_title("Overtext (Channel 0)")
            axes[1].axis('off')
            
            axes[2].imshow(undertext, cmap='gray', vmin=0, vmax=1)
            axes[2].set_title("Undertext (Channel 1)")
            axes[2].axis('off')
            
            plt.suptitle(f"{folio_name} - Layer Separation", fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(folio_output, "separation_preview.png"), dpi=150, bbox_inches='tight')
            plt.close()
            
            successful += 1
            
        except Exception as e:
            failed.append((folio_name, str(e)))
    
    # Summary
    print("\n" + "=" * 70)
    print("BATCH PROCESSING COMPLETE")
    print("=" * 70)
    print(f"✓ Successfully processed: {successful}/{len(folios)} folios")
    
    if failed:
        print(f"\n⚠ Failed: {len(failed)} folios")
        for folio, error in failed:
            print(f"    • {folio}: {error}")
    
    print(f"\nResults saved to: {OUTPUT_DIR}")
    print("\nEach folio folder contains:")
    print("  • overtext.tif - Visible text layer")
    print("  • undertext.tif - Hidden text layer")
    print("  • separation_preview.png - Visual comparison")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
