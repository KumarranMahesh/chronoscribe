"""
ChronoScribe V2 - Full-Resolution Training with Memory Efficiency
===================================================================

Train at native 7400×7400 resolution within 8GB VRAM using:
- Lazy loading (one folio at a time)
- Gradient accumulation (effective batch=4, actual batch=1)
- Mixed precision training (FP16)
- Checkpointing every 10 epochs for resume
- Graceful interruption with Ctrl+C

Author: ChronoScribe Project
Version: 2.4.0 (with train/val/test split)
"""

import os
import re
import gc
import json
import sys
import signal
import random
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from tifffile import imread, imwrite
from torchvision.transforms import functional as TF
from torch.amp import autocast, GradScaler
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
            # Fallback: simple key-value parser for YAML subset
            with open(config_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    if ':' in line:
                        key, val = line.split(':', 1)
                        key = key.strip()
                        val = val.strip().strip('"').strip("'")
                        # Try numeric conversion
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

# Defaults (config.yaml overrides these, CLI overrides config.yaml)
DEFAULT_DATA_ROOT = _CONFIG.get('data_root', r"C:\Dante Palimpsest for Kumarran")
DEFAULT_PATCH_SIZE = _CONFIG.get('patch_size', 256)
DEFAULT_PATCH_STRIDE = _CONFIG.get('patch_stride', 128)
DEFAULT_EPOCHS = _CONFIG.get('epochs', 300)
DEFAULT_LEARNING_RATE = _CONFIG.get('learning_rate', 0.001)
DEFAULT_GRAD_ACCUM_STEPS = _CONFIG.get('grad_accum_steps', 4)
DEFAULT_CHECKPOINT_EVERY = _CONFIG.get('checkpoint_every', 10)

BATCH_SIZE = 1  # Must be 1 for memory efficiency
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# ATTENTION U-NET MODEL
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
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CombinedLoss(nn.Module):
    """Hybrid loss: MSE + L1 + Edge preservation."""
    def __init__(self, mse_weight=0.5, l1_weight=0.3, edge_weight=0.2):
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.mse_weight = mse_weight
        self.l1_weight = l1_weight
        self.edge_weight = edge_weight
        
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
    
    def edge_loss(self, pred, target):
        total_edge_loss = 0
        for c in range(pred.shape[1]):
            pred_c = pred[:, c:c+1]
            target_c = target[:, c:c+1]
            
            pred_gx = F.conv2d(pred_c, self.sobel_x, padding=1)
            pred_gy = F.conv2d(pred_c, self.sobel_y, padding=1)
            target_gx = F.conv2d(target_c, self.sobel_x, padding=1)
            target_gy = F.conv2d(target_c, self.sobel_y, padding=1)
            
            total_edge_loss += self.l1(pred_gx, target_gx) + self.l1(pred_gy, target_gy)
        
        return total_edge_loss / pred.shape[1]
    
    def forward(self, pred, target):
        mse_loss = self.mse(pred, target)
        l1_loss = self.l1(pred, target)
        edge_loss = self.edge_loss(pred, target)
        
        return (self.mse_weight * mse_loss + 
                self.l1_weight * l1_loss + 
                self.edge_weight * edge_loss)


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
# LAZY LOADING UTILITIES
# ============================================================================

def normalize(arr):
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max > arr_min:
        return (arr - arr_min) / (arr_max - arr_min)
    return np.zeros_like(arr)


def load_msi_cube_lazy(folio_path, target_bands=None):
    """Load MSI cube at native resolution - no resizing.
    
    Args:
        folio_path: Path to the folio folder
        target_bands: If provided, pad/trim to this number of bands
    """
    all_files = os.listdir(folio_path)
    valid_files = []
    
    for f in all_files:
        if not f.lower().endswith('.tif'):
            continue
        meta = parse_dante_filename(f)
        if meta['Valid_Input']:
            valid_files.append(meta)
    
    if len(valid_files) == 0:
        return None
    
    valid_files.sort(key=lambda x: (x.get('Wavelength', 0), x['Band_Number']))
    
    tensor_list = []
    for meta in valid_files:
        fpath = os.path.join(folio_path, meta['Filename'])
        img = imread(fpath).astype(np.float32)
        if img.ndim == 3:
            img = img[:, :, 0]
        if img.max() > 1.0:
            img = img / 65535.0
        tensor_list.append(torch.from_numpy(img).unsqueeze(0))
    
    msi_cube = torch.cat(tensor_list, dim=0)
    
    # Pad or trim to target bands if specified
    if target_bands is not None:
        actual_bands = msi_cube.shape[0]
        if actual_bands < target_bands:
            # Pad with zeros
            padding = torch.zeros(target_bands - actual_bands, msi_cube.shape[1], msi_cube.shape[2])
            msi_cube = torch.cat([msi_cube, padding], dim=0)
        elif actual_bands > target_bands:
            # Trim
            msi_cube = msi_cube[:target_bands]
    
    return msi_cube


def load_targets_lazy(folio_name, targets_dir):
    """Load PC1 and Quotient targets at native resolution."""
    target_folder = os.path.join(targets_dir, folio_name)
    
    pc1_path = os.path.join(target_folder, "PC1.tif")
    quotient_path = os.path.join(target_folder, "Quotient.tif")
    
    if not os.path.exists(pc1_path) or not os.path.exists(quotient_path):
        return None
    
    # Load as float32
    pc1 = imread(pc1_path).astype(np.float32)
    quotient = imread(quotient_path).astype(np.float32)
    
    # --- CHANGE START ---
    # DO NOT use the normalize() function here.
    # The targets are already generated in 0-1 range by the generator.
    # If we re-normalize, we destroy relative contrast of the parchment.
    
    # Just clip to be safe
    pc1 = np.clip(pc1, 0, 1)
    quotient = np.clip(quotient, 0, 1)
    # --- CHANGE END ---
    
    # Stack as (2, H, W)
    pc1_tensor = torch.from_numpy(pc1).unsqueeze(0)
    quotient_tensor = torch.from_numpy(quotient).unsqueeze(0)
    
    return torch.cat([pc1_tensor, quotient_tensor], dim=0)


def get_available_folios(data_root, targets_dir):
    """Get list of folios that have both MSI data and targets."""
    folios = []
    
    for item in os.listdir(data_root):
        if not item.startswith("Dante_"):
            continue
        
        folio_path = os.path.join(data_root, item)
        target_folder = os.path.join(targets_dir, item)
        
        if not os.path.isdir(folio_path):
            continue
        
        # Check targets exist
        if not os.path.exists(os.path.join(target_folder, "PC1.tif")):
            continue
        if not os.path.exists(os.path.join(target_folder, "Quotient.tif")):
            continue
        
        folios.append(item)
    
    return sorted(folios)


def split_folios(folios, val_ratio=0.10, test_ratio=0.10, seed=42, split_file=None):
    """Split folios into train/val/test sets, saving the split for reproducibility.
    
    If split_file exists and contains the same folios, reload the saved split.
    Otherwise create a new split and save it.
    
    Args:
        folios: sorted list of folio names
        val_ratio: fraction for validation (default 10%)
        test_ratio: fraction for test (default 10%)
        seed: random seed for reproducibility
        split_file: path to JSON file for persisting the split
    
    Returns:
        dict with keys 'train', 'val', 'test' -> list of folio names
    """
    # Try to load existing split
    if split_file and os.path.exists(split_file):
        with open(split_file, 'r') as f:
            saved = json.load(f)
        
        # Verify the saved split covers the same folios
        saved_all = sorted(saved.get('train', []) + saved.get('val', []) + saved.get('test', []))
        if saved_all == sorted(folios):
            print(f"   Loaded existing data split from {os.path.basename(split_file)}")
            return saved
        else:
            print(f"   ⚠ Folios changed since last split, creating new split")
    
    # Create new split
    rng = random.Random(seed)
    shuffled = list(folios)
    rng.shuffle(shuffled)
    
    n = len(shuffled)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))
    n_train = n - n_val - n_test
    
    # Ensure at least 1 folio in each split
    if n_train < 1:
        n_train = 1
        n_val = max(1, (n - 1) // 2)
        n_test = n - n_train - n_val
    
    split = {
        'train': sorted(shuffled[:n_train]),
        'val': sorted(shuffled[n_train:n_train + n_val]),
        'test': sorted(shuffled[n_train + n_val:]),
        'seed': seed,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
    }
    
    # Save split
    if split_file:
        os.makedirs(os.path.dirname(split_file), exist_ok=True) if os.path.dirname(split_file) else None
        with open(split_file, 'w') as f:
            json.dump(split, f, indent=2)
        print(f"   Saved data split to {os.path.basename(split_file)}")
    
    return split


def compute_validation_loss(model, criterion, val_folios, data_root, targets_dir,
                            n_bands, patch_size, device):
    """Compute average loss on validation folios (no gradient, memory-efficient)."""
    model.eval()
    total_loss = 0.0
    n_patches = 0
    
    with torch.no_grad():
        for folio_name in val_folios:
            folio_path = os.path.join(data_root, folio_name)
            msi_cube = load_msi_cube_lazy(folio_path, target_bands=n_bands)
            target = load_targets_lazy(folio_name, targets_dir)
            
            if msi_cube is None or target is None:
                continue
            
            if target.shape[1:] != msi_cube.shape[1:]:
                from torchvision.transforms import functional as TF
                target = TF.resize(target, msi_cube.shape[1:], antialias=True)
            
            _, H, W = msi_cube.shape
            
            # Sample a grid of non-overlapping patches for consistent evaluation
            for y in range(0, H - patch_size + 1, patch_size):
                for x in range(0, W - patch_size + 1, patch_size):
                    msi_patch = msi_cube[:, y:y+patch_size, x:x+patch_size].unsqueeze(0).to(device)
                    target_patch = target[:, y:y+patch_size, x:x+patch_size].unsqueeze(0).to(device)
                    
                    with autocast('cuda'):
                        output = model(msi_patch)
                        loss = criterion(output, target_patch)
                    
                    total_loss += loss.item()
                    n_patches += 1
                    
                    del msi_patch, target_patch, output, loss
            
            del msi_cube, target
            gc.collect()
            torch.cuda.empty_cache()
    
    model.train()
    return total_loss / max(1, n_patches)


def extract_random_patches(msi_cube, target, patch_size, n_patches):
    """Extract random patches from a folio."""
    _, H, W = msi_cube.shape
    
    patches_msi = []
    patches_target = []
    
    max_y = H - patch_size
    max_x = W - patch_size
    
    for _ in range(n_patches):
        y = random.randint(0, max_y)
        x = random.randint(0, max_x)
        
        msi_patch = msi_cube[:, y:y+patch_size, x:x+patch_size]
        target_patch = target[:, y:y+patch_size, x:x+patch_size]
        
        # Random augmentation
        if random.random() > 0.5:
            # Horizontal flip
            if random.random() > 0.5:
                msi_patch = torch.flip(msi_patch, dims=[-1])
                target_patch = torch.flip(target_patch, dims=[-1])
            # Vertical flip
            if random.random() > 0.5:
                msi_patch = torch.flip(msi_patch, dims=[-2])
                target_patch = torch.flip(target_patch, dims=[-2])
            # Random rotation
            if random.random() > 0.5:
                k = random.choice([1, 2, 3])
                msi_patch = torch.rot90(msi_patch, k, dims=[-2, -1])
                target_patch = torch.rot90(target_patch, k, dims=[-2, -1])
        
        patches_msi.append(msi_patch)
        patches_target.append(target_patch)
    
    return patches_msi, patches_target


# ============================================================================
# INFERENCE
# ============================================================================

def infer_full_resolution(model, msi_cube, patch_size=256, stride=64, device='cuda'):
    """Run inference with Gaussian blending."""
    model.eval()
    
    _, H, W = msi_cube.shape
    n_output = 2
    
    output = torch.zeros(n_output, H, W, device=device)
    weight_sum = torch.zeros(1, H, W, device=device)
    
    # Create Gaussian window
    sigma = patch_size / 3.5
    coords = torch.arange(patch_size).float() - (patch_size - 1) / 2
    gauss_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    gauss_2d = gauss_1d.unsqueeze(1) * gauss_1d.unsqueeze(0)
    gauss_2d = (gauss_2d / gauss_2d.max()).to(device)
    
    with torch.no_grad():
        y_positions = list(range(0, H - patch_size + 1, stride))
        x_positions = list(range(0, W - patch_size + 1, stride))
        
        if y_positions[-1] + patch_size < H:
            y_positions.append(H - patch_size)
        if x_positions[-1] + patch_size < W:
            x_positions.append(W - patch_size)
        
        for y in tqdm(y_positions, desc="Inference", leave=False):
            for x in x_positions:
                patch = msi_cube[:, y:y+patch_size, x:x+patch_size].unsqueeze(0).to(device)
                
                with autocast('cuda'):
                    pred = model(patch).squeeze(0).float()
                
                output[:, y:y+patch_size, x:x+patch_size] += pred * gauss_2d
                weight_sum[:, y:y+patch_size, x:x+patch_size] += gauss_2d
    
    output = output / weight_sum.clamp(min=1e-8)
    return output.cpu()


# ============================================================================
# CHECKPOINT HELPERS
# ============================================================================

def save_checkpoint(path, epoch, model, optimizer, scheduler, scaler, loss, best_loss, n_bands, losses, val_losses=None):
    """Save a full training checkpoint with all state needed for resume."""
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'loss': loss,
        'best_loss': best_loss,
        'n_spectral_bands': n_bands,
        'losses': losses,
    }
    if val_losses is not None:
        state['val_losses'] = val_losses
    torch.save(state, path)


# ============================================================================
# TRAINING
# ============================================================================

def train(args):
    data_root = args.data_root
    targets_dir = args.targets_dir
    checkpoint_dir = args.checkpoint_dir
    results_dir = args.results_dir
    patch_size = args.patch_size
    grad_accum = args.grad_accum
    checkpoint_every = args.checkpoint_every
    lr = args.lr

    print("=" * 70)
    print("CHRONOSCRIBE V2 - FULL RESOLUTION TRAINING")
    print("=" * 70)
    print(f"  Device:          {DEVICE}")
    print(f"  Data Root:       {data_root}")
    print(f"  Targets:         {targets_dir}")
    print(f"  Checkpoints:     {checkpoint_dir}")
    print(f"  Patch Size:      {patch_size}×{patch_size}")
    print(f"  Batch Size:      {BATCH_SIZE} (effective: {BATCH_SIZE * grad_accum})")
    print(f"  Learning Rate:   {lr}")
    print(f"  Mixed Precision: Enabled")
    print(f"  Epochs:          {args.epochs}")
    print("=" * 70)
    
    # Validate data root
    if not os.path.isdir(data_root):
        print(f"\n❌ Data root not found: {data_root}")
        print("   Set data_root in config.yaml or use --data-root <path>")
        return
    
    # Create directories
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    # Check targets
    if not os.path.exists(targets_dir):
        print(f"\n❌ Targets directory not found: {targets_dir}")
        print("   Run generate_targets_fullres.py first!")
        return
    
    # Get available folios and split
    print("\n[1/5] Finding available folios...")
    folios = get_available_folios(data_root, targets_dir)
    
    if len(folios) == 0:
        print("❌ No folios found with matching targets!")
        return
    
    print(f"   ✓ Found {len(folios)} folios with targets")
    
    # Train/Val/Test split
    split_file = os.path.join(checkpoint_dir, "data_split.json")
    split = split_folios(
        folios,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        split_file=split_file
    )
    
    train_folios = split['train']
    val_folios = split['val']
    test_folios = split['test']
    
    print(f"   Train: {len(train_folios)} folios")
    print(f"   Val:   {len(val_folios)} folios  {val_folios}")
    print(f"   Test:  {len(test_folios)} folios  {test_folios}")
    
    # Determine number of bands from first folio
    first_folio_path = os.path.join(data_root, folios[0])
    sample_cube = load_msi_cube_lazy(first_folio_path)
    n_bands = sample_cube.shape[0]
    native_res = (sample_cube.shape[1], sample_cube.shape[2])
    del sample_cube
    gc.collect()
    
    print(f"   ✓ Spectral bands: {n_bands}")
    print(f"   ✓ Native resolution: {native_res[0]}×{native_res[1]}")
    
    # Initialize model
    print(f"\n[2/5] Initializing Attention U-Net...")
    model = AttentionUNet(
        n_spectral_bands=n_bands,
        n_output_channels=2
    ).to(DEVICE)
    
    print(f"   ✓ Parameters: {model.count_parameters():,}")
    
    # Optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = CombinedLoss().to(DEVICE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    scaler = GradScaler('cuda')
    
    # Resume from checkpoint
    start_epoch = 0
    best_loss = float('inf')
    losses = []
    val_losses = []
    
    if args.resume:
        latest_path = os.path.join(checkpoint_dir, "latest.pth")
        if os.path.exists(latest_path):
            print(f"   Loading checkpoint: {latest_path}")
            checkpoint = torch.load(latest_path, map_location=DEVICE)
            model.load_state_dict(checkpoint['model_state_dict'])
            
            # Restore optimizer
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # Restore scheduler
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            else:
                # Fast-forward scheduler to the correct epoch
                for _ in range(checkpoint['epoch'] + 1):
                    scheduler.step()
            
            # Restore scaler
            if 'scaler_state_dict' in checkpoint:
                scaler.load_state_dict(checkpoint['scaler_state_dict'])
            
            # Restore best loss
            best_loss = checkpoint.get('best_loss', checkpoint.get('loss', float('inf')))
            
            # Restore loss history
            losses = checkpoint.get('losses', [])
            val_losses = checkpoint.get('val_losses', [])
            
            start_epoch = checkpoint['epoch'] + 1
            print(f"   ✓ Resumed from epoch {start_epoch} (best_loss={best_loss:.6f})")
        else:
            print(f"   ⚠ No checkpoint found at {latest_path}, starting fresh")
    
    # Patches per folio (based on native resolution)
    patches_per_epoch = max(100, (native_res[0] // patch_size) * (native_res[1] // patch_size))
    
    # Training loop
    print(f"\n[3/5] Training for {args.epochs} epochs (starting from epoch {start_epoch + 1})...")
    print(f"   Patches per folio: {patches_per_epoch}")
    print(f"   Validation every epoch on {len(val_folios)} held-out folios")
    print("=" * 70)
    
    # --- Graceful interruption handler ---
    interrupted = False
    
    def handle_interrupt(signum, frame):
        nonlocal interrupted
        if interrupted:
            print("\n\n⚡ Force quit. Progress since last checkpoint may be lost.")
            sys.exit(1)
        interrupted = True
        print("\n\n⏸  Ctrl+C detected — finishing current epoch and saving checkpoint...")
        print("   (Press Ctrl+C again to force quit)\n")
    
    original_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, handle_interrupt)
    # ---
    
    try:
        for epoch in range(start_epoch, args.epochs):
            if interrupted:
                break
            
            model.train()
            epoch_loss = 0
            n_updates = 0
            
            # Shuffle TRAIN folios each epoch (never touch val/test)
            train_order = list(train_folios)
            random.shuffle(train_order)
            
            pbar = tqdm(train_order, desc=f"Epoch {epoch+1}/{args.epochs}", leave=False)
            
            for folio_name in pbar:
                if interrupted:
                    break
                
                # Load folio data
                folio_path = os.path.join(data_root, folio_name)
                msi_cube = load_msi_cube_lazy(folio_path, target_bands=n_bands)
                target = load_targets_lazy(folio_name, targets_dir)
                
                if msi_cube is None or target is None:
                    continue
                
                # Resize target to match MSI cube if needed
                if target.shape[1:] != msi_cube.shape[1:]:
                    target = TF.resize(target, msi_cube.shape[1:], antialias=True)
                
                # Extract random patches
                patches_msi, patches_target = extract_random_patches(
                    msi_cube, target, patch_size, patches_per_epoch
                )
                
                # Free memory
                del msi_cube, target
                gc.collect()
                
                # Process patches with gradient accumulation
                optimizer.zero_grad()
                accum_loss = 0
                
                for i, (msi_patch, target_patch) in enumerate(zip(patches_msi, patches_target)):
                    msi_patch = msi_patch.unsqueeze(0).to(DEVICE)
                    target_patch = target_patch.unsqueeze(0).to(DEVICE)
                    
                    with autocast('cuda'):
                        output = model(msi_patch)

                        if torch.isnan(target_patch).any():
                            continue # Skip bad targets

                        loss = criterion(output, target_patch)
                        loss = loss / grad_accum
                    
                    scaler.scale(loss).backward()
                    accum_loss += loss.item()
                    
                    # Update every grad_accum steps
                    if (i + 1) % grad_accum == 0:
                        # Unscale gradients first to allow clipping
                        scaler.unscale_(optimizer)
                        
                        # Clip gradients to prevent explosion (NaNs)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad()
                        
                        epoch_loss += accum_loss
                        n_updates += 1
                        accum_loss = 0
                    
                    # Free patch memory
                    del msi_patch, target_patch, output, loss
                
                # Flush remaining accumulated gradients (leftover patches)
                if len(patches_msi) % grad_accum != 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    epoch_loss += accum_loss
                    n_updates += 1
                    accum_loss = 0
                
                # Clean up
                del patches_msi, patches_target
                gc.collect()
                torch.cuda.empty_cache()
                
                pbar.set_postfix({'loss': f'{epoch_loss / max(1, n_updates):.6f}'})
            
            avg_loss = epoch_loss / max(1, n_updates)
            losses.append(avg_loss)
            scheduler.step()
            
            # Compute validation loss
            val_loss = compute_validation_loss(
                model, criterion, val_folios, data_root, targets_dir,
                n_bands, patch_size, DEVICE
            )
            val_losses.append(val_loss)
            
            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == start_epoch:
                lr_now = scheduler.get_last_lr()[0]
                print(f"  Epoch {epoch+1:3d}: Train={avg_loss:.6f}, Val={val_loss:.6f}, LR={lr_now:.2e}, Best_Val={best_loss:.6f}")
            
            # Save best model (by VALIDATION loss)
            if val_loss < best_loss:
                best_loss = val_loss
                save_checkpoint(
                    os.path.join(checkpoint_dir, "best.pth"),
                    epoch, model, optimizer, scheduler, scaler, avg_loss, best_loss, n_bands, losses,
                    val_losses=val_losses
                )
            
            if (epoch + 1) % checkpoint_every == 0:
                save_checkpoint(
                    os.path.join(checkpoint_dir, f"epoch_{epoch+1}.pth"),
                    epoch, model, optimizer, scheduler, scaler, avg_loss, best_loss, n_bands, losses,
                    val_losses=val_losses
                )
            
            # Always save latest for resume
            save_checkpoint(
                os.path.join(checkpoint_dir, "latest.pth"),
                epoch, model, optimizer, scheduler, scaler, avg_loss, best_loss, n_bands, losses,
                val_losses=val_losses
            )
        
        if interrupted:
            # Save one final checkpoint on interruption
            save_checkpoint(
                os.path.join(checkpoint_dir, "latest.pth"),
                epoch, model, optimizer, scheduler, scaler,
                avg_loss if 'avg_loss' in dir() else best_loss,
                best_loss, n_bands, losses,
                val_losses=val_losses
            )
            print(f"\n✓ Checkpoint saved at epoch {epoch + 1}.")
            print(f"\n📌 To resume training, run:")
            print(f"   python train_v2_fullres.py --resume")
            return
        
        print(f"\n✓ Training complete! Best val loss: {best_loss:.6f}")
        
        # ============================================================
        # TEST SET EVALUATION (on held-out folios)
        # ============================================================
        print(f"\n[4/5] Evaluating on {len(test_folios)} held-out TEST folios...")
        
        checkpoint = torch.load(os.path.join(checkpoint_dir, "best.pth"), map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        test_loss = compute_validation_loss(
            model, criterion, test_folios, data_root, targets_dir,
            n_bands, patch_size, DEVICE
        )
        
        print(f"   Test Loss (on unseen folios): {test_loss:.6f}")
        print(f"   Best Val Loss:                {best_loss:.6f}")
        print(f"   Test folios: {test_folios}")
        
        # Save test metrics
        test_metrics = {
            'test_loss': test_loss,
            'best_val_loss': best_loss,
            'test_folios': test_folios,
            'train_folios': train_folios,
            'val_folios': val_folios,
            'total_epochs': len(losses),
        }
        with open(os.path.join(results_dir, "test_metrics.json"), 'w') as f:
            json.dump(test_metrics, f, indent=2)
        
        # Inference on first TEST folio for visualization
        print(f"\n[5/5] Running inference on test folio ({test_folios[0]})...")
        
        test_folio = test_folios[0]
        folio_path = os.path.join(data_root, test_folio)
        msi_cube = load_msi_cube_lazy(folio_path, target_bands=n_bands)
        target = load_targets_lazy(test_folio, targets_dir)
        
        if target.shape[1:] != msi_cube.shape[1:]:
            target = TF.resize(target, msi_cube.shape[1:], antialias=True)
        
        prediction = infer_full_resolution(model, msi_cube, patch_size=patch_size, stride=64, device=DEVICE)
        
        # Save results
        pred_overtext = prediction[0].numpy()
        pred_undertext = prediction[1].numpy()
        
        imwrite(os.path.join(results_dir, "fullres_overtext.tif"), pred_overtext.astype(np.float32))
        imwrite(os.path.join(results_dir, "fullres_undertext.tif"), pred_undertext.astype(np.float32))
        
        # Visualization with train/val/test curves
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        # Training & validation loss curves
        axes[0, 0].plot(losses, color='#2E86AB', label='Train', alpha=0.8)
        axes[0, 0].plot(val_losses, color='#E8420C', label='Validation', alpha=0.8)
        axes[0, 0].axhline(y=test_loss, color='#2CA02C', linestyle='--', label=f'Test={test_loss:.4f}')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training & Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Info panel
        axes[0, 1].axis('off')
        info_text = (
            f"DATA SPLIT\n"
            f"  Train: {len(train_folios)} folios\n"
            f"  Val:   {len(val_folios)} folios\n"
            f"  Test:  {len(test_folios)} folios\n\n"
            f"METRICS\n"
            f"  Best Val Loss:  {best_loss:.6f}\n"
            f"  Test Loss:      {test_loss:.6f}\n"
            f"  Total Epochs:   {len(losses)}\n\n"
            f"TEST FOLIOS (unseen)\n"
            f"  {', '.join(test_folios)}"
        )
        axes[0, 1].text(0.05, 0.95, info_text, fontsize=10, va='top', family='monospace',
                       transform=axes[0, 1].transAxes,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        # Target vs Prediction for test folio
        target_overtext = target[0].numpy()
        target_undertext = target[1].numpy()
        
        axes[0, 2].imshow(target_overtext, cmap='gray', vmin=0, vmax=1)
        axes[0, 2].set_title(f'Target: Overtext (PC1)\n{test_folio}', fontweight='bold')
        axes[0, 2].axis('off')
        
        axes[1, 0].imshow(pred_overtext, cmap='gray', vmin=0, vmax=1)
        axes[1, 0].set_title('Prediction: Overtext', fontweight='bold')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(pred_undertext, cmap='gray', vmin=0, vmax=1)
        axes[1, 1].set_title('Prediction: Undertext', fontweight='bold')
        axes[1, 1].axis('off')
        
        # Composite
        h, w = pred_overtext.shape
        composite = np.zeros((h, w, 3))
        composite[:, :, 0] = pred_undertext
        composite[:, :, 1] = pred_overtext
        composite[:, :, 2] = pred_undertext
        axes[1, 2].imshow(composite)
        axes[1, 2].set_title('Composite (Green=Over, Magenta=Under)', fontweight='bold')
        axes[1, 2].axis('off')
        
        plt.suptitle(f'ChronoScribe V2 - Test Evaluation on UNSEEN Folio: {test_folio}',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, "fullres_training_results.png"), dpi=150)
        print(f"✓ Results saved to: {results_dir}")
        
        print("\n" + "=" * 70)
        print("FULL RESOLUTION TRAINING COMPLETE!")
        print("=" * 70)
        print(f"  Train folios: {len(train_folios)}")
        print(f"  Val folios:   {len(val_folios)}")
        print(f"  Test folios:  {len(test_folios)} (unseen during training)")
        print(f"  Best Val Loss:  {best_loss:.6f}")
        print(f"  Test Loss:      {test_loss:.6f}")
        print("=" * 70)
    
    finally:
        # Restore original signal handler
        signal.signal(signal.SIGINT, original_sigint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ChronoScribe V2 Full-Resolution Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Start fresh training:
    python train_v2_fullres.py

  Resume interrupted training:
    python train_v2_fullres.py --resume

  Train on a different machine (different dataset location):
    python train_v2_fullres.py --data-root "D:\\Datasets\\Dante Palimpsest"

  Custom epochs and learning rate:
    python train_v2_fullres.py --epochs 500 --lr 0.0005

  Pause training:
    Press Ctrl+C once — the script will save a checkpoint and exit safely.
        """
    )
    parser.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT,
                        help=f"Path to dataset root containing Dante_* folders (default: from config.yaml)")
    parser.add_argument("--targets-dir", type=str, default=None,
                        help="Path to targets directory (default: <script_dir>/targets_fullres)")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="Path to checkpoint directory (default: <script_dir>/checkpoints_fullres)")
    parser.add_argument("--results-dir", type=str, default=None,
                        help="Path to results directory (default: <script_dir>/results_fullres)")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                        help=f"Number of training epochs (default: {DEFAULT_EPOCHS})")
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE,
                        help=f"Learning rate (default: {DEFAULT_LEARNING_RATE})")
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE,
                        help=f"Training patch size (default: {DEFAULT_PATCH_SIZE})")
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM_STEPS,
                        help=f"Gradient accumulation steps (default: {DEFAULT_GRAD_ACCUM_STEPS})")
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY,
                        help=f"Save checkpoint every N epochs (default: {DEFAULT_CHECKPOINT_EVERY})")
    parser.add_argument("--val-ratio", type=float, default=0.10,
                        help="Fraction of folios for validation (default: 0.10)")
    parser.add_argument("--test-ratio", type=float, default=0.10,
                        help="Fraction of folios for test (default: 0.10)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for data split (default: 42)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint")
    
    args = parser.parse_args()
    
    # Apply defaults for directory paths
    if args.targets_dir is None:
        args.targets_dir = os.path.join(SCRIPT_DIR, "targets_fullres")
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(SCRIPT_DIR, "checkpoints_fullres")
    if args.results_dir is None:
        args.results_dir = os.path.join(SCRIPT_DIR, "results_fullres")
    
    try:
        train(args)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
