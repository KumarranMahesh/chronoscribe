"""
ChronoScribe V2 - Full-Resolution Batch Inference
===================================================

Run trained model on ALL folios at native resolution.

Author: ChronoScribe Project
Version: 2.3.0
"""

import os
import re
import gc
import argparse
import torch
import torch.nn as nn
import numpy as np
from tifffile import imread, imwrite
from torch.amp import autocast
from tqdm import tqdm
import matplotlib.pyplot as plt


# ============================================================================
# CONFIGURATION LOADING
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def load_config():
    """Load configuration from config.yaml if available."""
    config_path = os.path.join(SCRIPT_DIR, "config.yaml")
    config = {}
    if os.path.exists(config_path):
        try:
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f) or {}
        except ImportError:
            with open(config_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    if ':' in line:
                        key, val = line.split(':', 1)
                        key = key.strip()
                        val = val.strip().strip('"').strip("'")
                        try:
                            val = int(val)
                        except ValueError:
                            try:
                                val = float(val)
                            except ValueError:
                                pass
                        config[key] = val
    return config

_CONFIG = load_config()
DEFAULT_DATA_ROOT = _CONFIG.get('data_root', r"C:\Dante Palimpsest for Kumarran")
DEFAULT_INFERENCE_STRIDE = _CONFIG.get('inference_stride', 32)

PATCH_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# MODEL DEFINITION
# ============================================================================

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
        
        return torch.clamp(self.outc(d1), 0.0, 1.0)


# ============================================================================
# UTILITIES
# ============================================================================

def parse_dante_filename(filename):
    pattern = r"(.+?)\+(M|W|TX)(\d{3,4})([A-Z0-9]+)?_(\d{3})_F\.tif$"
    match = re.search(pattern, filename, re.IGNORECASE)
    
    if not match:
        return {"Filename": filename, "Valid_Input": False}
    
    mode_str = match.group(2).upper()
    valid = mode_str in ['M', 'W']
    
    return {
        "Filename": filename,
        "Wavelength": int(match.group(3)),
        "Band_Number": int(match.group(5)),
        "Valid_Input": valid
    }


def normalize(arr):
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max > arr_min:
        return (arr - arr_min) / (arr_max - arr_min)
    return np.zeros_like(arr)


def load_msi_cube(folio_path, target_bands):
    """Load MSI cube at native resolution with SAFE normalization."""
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
            
        # --- FIX STARTS HERE ---
        # Do NOT use min-max normalize()!
        # Preserving relative intensity is crucial.
        if img.max() > 1.0:
            img = img / 65535.0
        # --- FIX ENDS HERE ---

        tensor_list.append(torch.from_numpy(img).unsqueeze(0))
    
    msi_cube = torch.cat(tensor_list, dim=0)
    actual_bands = msi_cube.shape[0]
    
    # Pad/trim to match model
    if actual_bands < target_bands:
        padding = torch.zeros(target_bands - actual_bands, msi_cube.shape[1], msi_cube.shape[2])
        msi_cube = torch.cat([msi_cube, padding], dim=0)
    elif actual_bands > target_bands:
        msi_cube = msi_cube[:target_bands]
    
    return msi_cube, actual_bands


def create_gaussian_window(size, sigma=None):
    if sigma is None:
        sigma = size / 3.5
    
    coords = torch.arange(size).float() - (size - 1) / 2
    gauss_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    gauss_2d = gauss_1d.unsqueeze(1) * gauss_1d.unsqueeze(0)
    return gauss_2d / gauss_2d.max()


def infer_full_resolution(model, msi_cube, patch_size=256, stride=32, device='cuda'):
    """Memory-efficient inference with Gaussian blending."""
    model.eval()
    
    _, H, W = msi_cube.shape
    n_output = 2
    
    # Use CPU for accumulation to save GPU memory
    output = torch.zeros(n_output, H, W)
    weight_sum = torch.zeros(1, H, W)
    
    gaussian_window = create_gaussian_window(patch_size)
    
    y_positions = list(range(0, H - patch_size + 1, stride))
    x_positions = list(range(0, W - patch_size + 1, stride))
    
    if y_positions[-1] + patch_size < H:
        y_positions.append(H - patch_size)
    if x_positions[-1] + patch_size < W:
        x_positions.append(W - patch_size)
    
    total_patches = len(y_positions) * len(x_positions)
    
    with torch.no_grad():
        pbar = tqdm(total=total_patches, desc="  Inference", leave=False)
        
        for y in y_positions:
            for x in x_positions:
                patch = msi_cube[:, y:y+patch_size, x:x+patch_size].unsqueeze(0).to(device)
                
                with autocast('cuda'):
                    pred = model(patch).squeeze(0).float().cpu()
                
                output[:, y:y+patch_size, x:x+patch_size] += pred * gaussian_window
                weight_sum[:, y:y+patch_size, x:x+patch_size] += gaussian_window
                
                pbar.update(1)
        
        pbar.close()
    
    output = output / weight_sum.clamp(min=1e-8)
    return output


def get_all_folios(data_root):
    folios = []
    for item in os.listdir(data_root):
        if os.path.isdir(os.path.join(data_root, item)) and item.startswith("Dante_"):
            folios.append(item)
    return sorted(folios)


# ============================================================================
# MAIN
# ============================================================================

def main(args):
    data_root = args.data_root
    checkpoint_path = args.checkpoint
    output_dir = args.output_dir
    stride = args.stride

    print("=" * 70)
    print("CHRONOSCRIBE V2 - FULL-RESOLUTION BATCH INFERENCE")
    print("=" * 70)
    print(f"  Device:     {DEVICE}")
    print(f"  Data Root:  {data_root}")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Output:     {output_dir}")
    print(f"  Stride:     {stride}")
    print("=" * 70)
    
    # Validate data root
    if not os.path.isdir(data_root):
        print(f"\n❌ Data root not found: {data_root}")
        print("   Set data_root in config.yaml or use --data-root <path>")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("\n[1/3] Loading model...")
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        print("   Run train_v2_fullres.py first!")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    n_bands = checkpoint.get('n_spectral_bands', 39)
    
    model = AttentionUNet(n_spectral_bands=n_bands, n_output_channels=2).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"   ✓ Loaded model (epoch {checkpoint.get('epoch', '?')})")
    print(f"   ✓ Input bands: {n_bands}")
    if 'best_loss' in checkpoint:
        print(f"   ✓ Best loss: {checkpoint['best_loss']:.6f}")
    
    # Get folios
    print("\n[2/3] Finding folios...")
    folios = get_all_folios(data_root)
    print(f"   ✓ Found {len(folios)} folios")
    
    # Filter if specific folio requested
    if args.folio:
        if args.folio in folios:
            folios = [args.folio]
            print(f"   ✓ Filtered to single folio: {args.folio}")
        else:
            print(f"   ❌ Folio '{args.folio}' not found in data root!")
            return

    # Process
    print("\n[3/3] Processing folios at native resolution...")
    print("=" * 70)
    
    successful = 0
    failed = []
    
    for folio_name in tqdm(folios, desc="Processing"):
        try:
            folio_path = os.path.join(data_root, folio_name)
            msi_cube, actual_bands = load_msi_cube(folio_path, n_bands)
            
            if msi_cube is None:
                failed.append((folio_name, "No valid bands"))
                continue
            
            H, W = msi_cube.shape[1], msi_cube.shape[2]
            
            folio_output = os.path.join(output_dir, folio_name)
            os.makedirs(folio_output, exist_ok=True)
            
            # Inference
            prediction = infer_full_resolution(
                model, msi_cube,
                patch_size=PATCH_SIZE,
                stride=stride,
                device=DEVICE
            )
            
            overtext = prediction[0].numpy()
            undertext = prediction[1].numpy()
            
            # Save full-resolution outputs
            imwrite(os.path.join(folio_output, "overtext.tif"), overtext.astype(np.float32))
            imwrite(os.path.join(folio_output, "undertext.tif"), undertext.astype(np.float32))
            
            # Create downscaled preview
            viz_scale = min(1.0, 2048 / max(H, W))
            viz_h, viz_w = int(H * viz_scale), int(W * viz_scale)
            
            from skimage.transform import resize
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            mid_band = min(actual_bands // 2, msi_cube.shape[0] - 1)
            axes[0].imshow(resize(msi_cube[mid_band].numpy(), (viz_h, viz_w)), cmap='gray')
            axes[0].set_title(f"Input (Band {mid_band})")
            axes[0].axis('off')
            
            axes[1].imshow(resize(overtext, (viz_h, viz_w)), cmap='gray', vmin=0, vmax=1)
            axes[1].set_title("Overtext")
            axes[1].axis('off')
            
            axes[2].imshow(resize(undertext, (viz_h, viz_w)), cmap='gray', vmin=0, vmax=1)
            axes[2].set_title("Undertext")
            axes[2].axis('off')
            
            plt.suptitle(f"{folio_name} ({H}×{W})", fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(folio_output, "separation_preview.png"), dpi=150)
            plt.close()
            
            successful += 1
            
            # Free memory
            del msi_cube, prediction
            gc.collect()
            torch.cuda.empty_cache()
            
        except Exception as e:
            failed.append((folio_name, str(e)))
    
    # Summary
    print("\n" + "=" * 70)
    print("BATCH INFERENCE COMPLETE")
    print("=" * 70)
    print(f"✓ Successfully processed: {successful}/{len(folios)} folios")
    
    if failed:
        print(f"\n⚠ Failed: {len(failed)} folios")
        for folio, error in failed:
            print(f"    • {folio}: {error}")
    
    print(f"\nResults saved to: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ChronoScribe V2 — Full-Resolution Batch Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Run inference (default paths from config.yaml):
    python batch_inference_fullres.py

  Run with custom dataset and checkpoint:
    python batch_inference_fullres.py --data-root "D:\\Datasets\\Dante" --checkpoint best.pth

  Use a larger stride for faster (but rougher) output:
    python batch_inference_fullres.py --stride 64
        """
    )
    parser.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT,
                        help="Path to dataset root containing Dante_* folders")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint (default: <script_dir>/checkpoints_fullres/best.pth)")
    parser.add_argument("--folio", type=str, help="Process only a specific folio (optional)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Path to output directory (default: <script_dir>/batch_results_fullres)")
    parser.add_argument("--stride", type=int, default=DEFAULT_INFERENCE_STRIDE,
                        help=f"Patch stride for inference — smaller = smoother (default: {DEFAULT_INFERENCE_STRIDE})")
    
    args = parser.parse_args()
    
    if args.checkpoint is None:
        args.checkpoint = os.path.join(SCRIPT_DIR, "checkpoints_fullres", "best.pth")
    if args.output_dir is None:
        args.output_dir = os.path.join(SCRIPT_DIR, "batch_results_fullres")
    
    try:
        main(args)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
