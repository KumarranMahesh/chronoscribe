"""
ChronoScribe V2 - Improved Dual-Head Training with Attention U-Net
===================================================================

A complete, improved training script for palimpsest layer separation.

KEY IMPROVEMENTS OVER V1:
1. Attention U-Net - Attention gates focus on text regions
2. Patch-Based Training - Extract 256×256 patches for more training data
3. Multi-Folio Support - Train on all available folios
4. Data Augmentation - Random flips, rotations, brightness
5. Full-Resolution Inference - Patch stitching for sharp output

Author: ChronoScribe Project
Version: 2.1.0
"""

import os
import re
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from tifffile import imread, imwrite
from torchvision.transforms import functional as TF
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_ROOT = r"C:\Dante Palimpsest for Kumarran"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TARGETS_DIR = os.path.join(SCRIPT_DIR, "targets")
CHECKPOINT_DIR = os.path.join(SCRIPT_DIR, "checkpoints_v2")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results_v2")

# Training settings
PATCH_SIZE = 256           # Size of training patches
PATCH_STRIDE = 128         # Overlap = PATCH_SIZE - PATCH_STRIDE = 128 pixels
BATCH_SIZE = 4             # Batch size (adjust based on GPU memory)
EPOCHS = 300               # Number of training epochs
LEARNING_RATE = 0.001      # Initial learning rate
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Full resolution for final inference
FULL_RES = (1024, 1024)


# ============================================================================
# ATTENTION U-NET MODEL
# ============================================================================

class DoubleConv(nn.Module):
    """Double convolution block: Conv->BN->ReLU->Conv->BN->ReLU"""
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
    """
    Attention Gate for U-Net skip connections.
    Focuses the network on relevant regions (text areas).
    """
    def __init__(self, F_g, F_l, F_int):
        """
        Args:
            F_g: Number of channels in gating signal (from decoder)
            F_l: Number of channels in skip connection (from encoder)
            F_int: Number of intermediate channels
        """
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
        """
        Args:
            g: Gating signal from decoder (upsampled)
            x: Skip connection from encoder
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class AttentionUNet(nn.Module):
    """
    U-Net with Attention Gates for palimpsest layer separation.
    
    The attention gates help the model focus on text regions,
    producing sharper, less pixelated output.
    """
    
    def __init__(self, n_spectral_bands, n_output_channels=2):
        super().__init__()
        
        # Encoder
        self.inc = DoubleConv(n_spectral_bands, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))
        
        # Decoder with Attention Gates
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
        
        # Output layer - 2 channels for dual-head
        self.outc = nn.Conv2d(64, n_output_channels, 1)
    
    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Decoder with attention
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
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CombinedLoss(nn.Module):
    """Hybrid loss: MSE + L1 + Perceptual-like edge loss."""
    def __init__(self, mse_weight=0.5, l1_weight=0.3, edge_weight=0.2):
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.mse_weight = mse_weight
        self.l1_weight = l1_weight
        self.edge_weight = edge_weight
        
        # Sobel filters for edge detection
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
    
    def edge_loss(self, pred, target):
        """Compute edge-preserving loss using Sobel gradients."""
        # Process each channel separately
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


# ============================================================================
# PATCH-BASED DATASET
# ============================================================================

class PatchDataset(Dataset):
    """
    Dataset that extracts overlapping patches from multiple folios.
    
    This dramatically increases training data and reduces overfitting.
    """
    
    def __init__(self, data_root, targets_dir, patch_size=256, stride=128, 
                 full_res=(1024, 1024), augment=True):
        super().__init__()
        self.data_root = data_root
        self.targets_dir = targets_dir
        self.patch_size = patch_size
        self.stride = stride
        self.full_res = full_res
        self.augment = augment
        
        # Find all available folio-target pairs
        self.folio_data = []
        self._load_all_data()
        
        # Precompute patch positions
        self.patches = []
        self._extract_patch_positions()
        
        print(f"✓ Dataset: {len(self.folio_data)} folios, {len(self.patches)} patches")
    
    def _load_all_data(self):
        """Load all folios that have matching targets, filtering for consistent band count."""
        available_folios = [d for d in os.listdir(self.targets_dir) 
                           if os.path.isdir(os.path.join(self.targets_dir, d))]
        
        # First pass: load all folios and track band counts
        temp_folios = []
        band_counts = {}
        
        for folio_name in available_folios:
            folio_path = os.path.join(self.data_root, folio_name)
            target_dir = os.path.join(self.targets_dir, folio_name)
            
            if not os.path.exists(folio_path):
                continue
            
            pc1_path = os.path.join(target_dir, "PC1.tif")
            quotient_path = os.path.join(target_dir, "Quotient.tif")
            
            if not os.path.exists(pc1_path) or not os.path.exists(quotient_path):
                continue
            
            # Load MSI cube
            msi_cube = self._load_msi_cube(folio_path)
            if msi_cube is None:
                continue
            
            n_bands = msi_cube.shape[0]
            band_counts[n_bands] = band_counts.get(n_bands, 0) + 1
            
            # Load targets
            pc1 = imread(pc1_path).astype(np.float32)
            quotient = imread(quotient_path).astype(np.float32)
            
            # Normalize targets
            pc1 = self._normalize(pc1)
            quotient = self._normalize(quotient)
            
            # Resize to full resolution
            msi_cube = TF.resize(msi_cube, self.full_res, antialias=True)
            
            pc1_tensor = torch.from_numpy(pc1).unsqueeze(0)
            pc1_tensor = TF.resize(pc1_tensor, self.full_res, antialias=True)
            
            quotient_tensor = torch.from_numpy(quotient).unsqueeze(0)
            quotient_tensor = TF.resize(quotient_tensor, self.full_res, antialias=True)
            
            # Stack targets: (2, H, W)
            dual_target = torch.cat([pc1_tensor, quotient_tensor], dim=0)
            
            temp_folios.append({
                'name': folio_name,
                'msi': msi_cube,           # (n_bands, H, W)
                'target': dual_target,     # (2, H, W)
                'n_bands': n_bands
            })
            
            print(f"  Loaded: {folio_name} ({n_bands} bands)")
        
        # Find the most common band count
        if band_counts:
            target_bands = max(band_counts.keys(), key=lambda x: band_counts[x])
            print(f"\n  Band count distribution: {band_counts}")
            print(f"  Filtering for {target_bands} bands (most common)...")
            
            # Filter folios to only keep those with the target band count
            for folio in temp_folios:
                if folio['n_bands'] == target_bands:
                    del folio['n_bands']  # Remove temporary field
                    self.folio_data.append(folio)
                else:
                    print(f"    Skipped: {folio['name']} ({folio['n_bands']} bands != {target_bands})")
            
            print(f"  ✓ Kept {len(self.folio_data)}/{len(temp_folios)} folios with {target_bands} bands")
    
    def _load_msi_cube(self, folio_path):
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
            return None
        
        valid_files.sort(key=lambda x: (x.get('Wavelength', 0), x['Band_Number']))
        
        tensor_list = []
        for meta in valid_files:
            fpath = os.path.join(folio_path, meta['Filename'])
            img = imread(fpath).astype(np.float32)
            if img.ndim == 3:
                img = img[:, :, 0]
            img = self._normalize(img)
            tensor_list.append(torch.from_numpy(img).unsqueeze(0))
        
        return torch.cat(tensor_list, dim=0)
    
    def _normalize(self, arr):
        """Min-max normalize to [0, 1]."""
        arr_min, arr_max = arr.min(), arr.max()
        if arr_max > arr_min:
            return (arr - arr_min) / (arr_max - arr_min)
        return np.zeros_like(arr)
    
    def _extract_patch_positions(self):
        """Precompute all valid patch positions."""
        H, W = self.full_res
        
        for folio_idx in range(len(self.folio_data)):
            for y in range(0, H - self.patch_size + 1, self.stride):
                for x in range(0, W - self.patch_size + 1, self.stride):
                    self.patches.append({
                        'folio_idx': folio_idx,
                        'y': y,
                        'x': x
                    })
    
    def __len__(self):
        return len(self.patches)
    
    def __getitem__(self, idx):
        patch_info = self.patches[idx]
        folio = self.folio_data[patch_info['folio_idx']]
        y, x = patch_info['y'], patch_info['x']
        
        # Extract patches
        msi_patch = folio['msi'][:, y:y+self.patch_size, x:x+self.patch_size]
        target_patch = folio['target'][:, y:y+self.patch_size, x:x+self.patch_size]
        
        # Data augmentation
        if self.augment and random.random() > 0.5:
            # Random horizontal flip
            if random.random() > 0.5:
                msi_patch = torch.flip(msi_patch, dims=[-1])
                target_patch = torch.flip(target_patch, dims=[-1])
            
            # Random vertical flip
            if random.random() > 0.5:
                msi_patch = torch.flip(msi_patch, dims=[-2])
                target_patch = torch.flip(target_patch, dims=[-2])
            
            # Random 90° rotation
            if random.random() > 0.5:
                k = random.choice([1, 2, 3])
                msi_patch = torch.rot90(msi_patch, k, dims=[-2, -1])
                target_patch = torch.rot90(target_patch, k, dims=[-2, -1])
            
            # Random brightness jitter (small)
            if random.random() > 0.7:
                factor = 0.9 + 0.2 * random.random()
                msi_patch = torch.clamp(msi_patch * factor, 0, 1)
        
        return msi_patch.float(), target_patch.float()


# ============================================================================
# INFERENCE WITH PATCH STITCHING
# ============================================================================

def infer_full_resolution(model, msi_cube, patch_size=256, stride=128, device='cuda'):
    """
    Run inference on full-resolution image using overlapping patches.
    Averages overlapping regions for smooth output.
    """
    model.eval()
    
    _, H, W = msi_cube.shape
    n_output = 2  # Dual-head output
    
    # Output accumulator and count
    output = torch.zeros(n_output, H, W, device=device)
    count = torch.zeros(1, H, W, device=device)
    
    with torch.no_grad():
        for y in range(0, H - patch_size + 1, stride):
            for x in range(0, W - patch_size + 1, stride):
                # Extract patch
                patch = msi_cube[:, y:y+patch_size, x:x+patch_size].unsqueeze(0).to(device)
                
                # Predict
                pred = model(patch).squeeze(0)
                
                # Accumulate
                output[:, y:y+patch_size, x:x+patch_size] += pred
                count[:, y:y+patch_size, x:x+patch_size] += 1
    
    # Average overlapping regions
    output = output / count.clamp(min=1)
    
    return output.cpu()


# ============================================================================
# TRAINING FUNCTION
# ============================================================================

def train():
    print("=" * 70)
    print("CHRONOSCRIBE V2 - ATTENTION U-NET WITH PATCH-BASED TRAINING")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Patch Size: {PATCH_SIZE}×{PATCH_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print("=" * 70)
    
    # Create directories
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Check if targets exist
    if not os.path.exists(TARGETS_DIR):
        print(f"\n❌ Targets directory not found: {TARGETS_DIR}")
        print("   Run generate_all_targets.py first!")
        return
    
    # Load dataset
    print("\n[1/5] Loading Patch Dataset...")
    dataset = PatchDataset(
        data_root=DATA_ROOT,
        targets_dir=TARGETS_DIR,
        patch_size=PATCH_SIZE,
        stride=PATCH_STRIDE,
        full_res=FULL_RES,
        augment=True
    )
    
    if len(dataset) == 0:
        print("❌ No patches found! Check that targets exist.")
        return
    
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, 
                           num_workers=0, pin_memory=True)
    
    # Get number of spectral bands from first folio
    n_bands = dataset.folio_data[0]['msi'].shape[0]
    
    # Initialize model
    print(f"\n[2/5] Initializing Attention U-Net...")
    print(f"   Input channels: {n_bands}")
    print(f"   Output channels: 2 (Overtext + Undertext)")
    
    model = AttentionUNet(
        n_spectral_bands=n_bands,
        n_output_channels=2
    ).to(DEVICE)
    
    print(f"   Parameters: {model.count_parameters():,}")
    
    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = CombinedLoss(mse_weight=0.5, l1_weight=0.3, edge_weight=0.2)
    criterion = criterion.to(DEVICE)
    
    # Cosine annealing scheduler for better convergence
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    # Training loop
    print(f"\n[3/5] Training for {EPOCHS} epochs...")
    print("=" * 70)
    
    losses = []
    best_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        batch_count = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)
        
        for msi_batch, target_batch in pbar:
            msi_batch = msi_batch.to(DEVICE)
            target_batch = target_batch.to(DEVICE)
            
            optimizer.zero_grad()
            output = model(msi_batch)
            loss = criterion(output, target_batch)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            batch_count += 1
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})
        
        avg_loss = epoch_loss / batch_count
        losses.append(avg_loss)
        scheduler.step()
        
        # Print progress
        if (epoch + 1) % 10 == 0 or epoch == 0:
            lr = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch+1:3d}: Loss={avg_loss:.6f}, LR={lr:.2e}, Best={best_loss:.6f}")
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
                'n_spectral_bands': n_bands,
            }, os.path.join(CHECKPOINT_DIR, "attention_unet_best.pth"))
        
        # Save periodic checkpoint
        if (epoch + 1) % 50 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss': avg_loss,
                'n_spectral_bands': n_bands,
            }, os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch+1}.pth"))
    
    print(f"\n✓ Training complete! Best loss: {best_loss:.6f}")
    
    # Load best model
    checkpoint = torch.load(os.path.join(CHECKPOINT_DIR, "attention_unet_best.pth"))
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded best model from epoch {checkpoint['epoch'] + 1}")
    
    # Full-resolution inference on first folio
    print(f"\n[4/5] Running Full-Resolution Inference...")
    
    test_folio = dataset.folio_data[0]
    msi_cube = test_folio['msi']
    target = test_folio['target']
    
    prediction = infer_full_resolution(
        model, msi_cube, 
        patch_size=PATCH_SIZE, 
        stride=PATCH_STRIDE//2,  # More overlap for smoother output
        device=DEVICE
    )
    
    pred_overtext = prediction[0].numpy()
    pred_undertext = prediction[1].numpy()
    target_overtext = target[0].numpy()
    target_undertext = target[1].numpy()
    
    # Calculate metrics
    mse_over = np.mean((pred_overtext - target_overtext) ** 2)
    mse_under = np.mean((pred_undertext - target_undertext) ** 2)
    
    print(f"\n{'='*50}")
    print("EVALUATION METRICS")
    print(f"{'='*50}")
    print(f"Overtext MSE:  {mse_over:.6f}")
    print(f"Undertext MSE: {mse_under:.6f}")
    
    # Visualization
    print(f"\n[5/5] Generating Visualizations...")
    
    fig = plt.figure(figsize=(20, 20))
    
    # Training curve
    ax1 = plt.subplot(4, 3, 1)
    ax1.plot(losses, linewidth=1, color='#2E86AB')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss', fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    ax2 = plt.subplot(4, 3, 2)
    ax2.plot(losses[50:] if len(losses) > 50 else losses, linewidth=1, color='#A23B72')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Loss (After Epoch 50)', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    ax3 = plt.subplot(4, 3, 3)
    ax3.axis('off')
    info_text = f"""
    TRAINING INFO
    
    Folios: {len(dataset.folio_data)}
    Patches: {len(dataset)}
    Batch Size: {BATCH_SIZE}
    Epochs: {EPOCHS}
    Best Loss: {best_loss:.6f}
    
    METRICS
    Overtext MSE: {mse_over:.6f}
    Undertext MSE: {mse_under:.6f}
    """
    ax3.text(0.1, 0.5, info_text, fontsize=10, va='center', family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # Overtext row
    ax4 = plt.subplot(4, 3, 4)
    ax4.imshow(target_overtext, cmap='gray', vmin=0, vmax=1)
    ax4.set_title('Target: Overtext (PC1)', fontweight='bold')
    ax4.axis('off')
    
    ax5 = plt.subplot(4, 3, 5)
    ax5.imshow(pred_overtext, cmap='gray', vmin=0, vmax=1)
    ax5.set_title('Prediction: Overtext', fontweight='bold')
    ax5.axis('off')
    
    ax6 = plt.subplot(4, 3, 6)
    diff_over = np.abs(pred_overtext - target_overtext)
    ax6.imshow(diff_over, cmap='hot', vmin=0, vmax=0.2)
    ax6.set_title('Error: Overtext', fontweight='bold')
    ax6.axis('off')
    
    # Undertext row
    ax7 = plt.subplot(4, 3, 7)
    ax7.imshow(target_undertext, cmap='gray', vmin=0, vmax=1)
    ax7.set_title('Target: Undertext (Quotient)', fontweight='bold')
    ax7.axis('off')
    
    ax8 = plt.subplot(4, 3, 8)
    ax8.imshow(pred_undertext, cmap='gray', vmin=0, vmax=1)
    ax8.set_title('Prediction: Undertext', fontweight='bold')
    ax8.axis('off')
    
    ax9 = plt.subplot(4, 3, 9)
    diff_under = np.abs(pred_undertext - target_undertext)
    ax9.imshow(diff_under, cmap='hot', vmin=0, vmax=0.2)
    ax9.set_title('Error: Undertext', fontweight='bold')
    ax9.axis('off')
    
    # Final outputs row
    ax10 = plt.subplot(4, 3, 10)
    ax10.imshow(pred_overtext, cmap='gray', vmin=0, vmax=1)
    ax10.set_title('FINAL OUTPUT:\nChannel 0 (Overtext)', fontweight='bold', color='green', fontsize=12)
    ax10.axis('off')
    
    ax11 = plt.subplot(4, 3, 11)
    ax11.imshow(pred_undertext, cmap='gray', vmin=0, vmax=1)
    ax11.set_title('FINAL OUTPUT:\nChannel 1 (Undertext)', fontweight='bold', color='red', fontsize=12)
    ax11.axis('off')
    
    ax12 = plt.subplot(4, 3, 12)
    composite = np.zeros((FULL_RES[0], FULL_RES[1], 3))
    composite[:, :, 0] = pred_undertext
    composite[:, :, 1] = pred_overtext
    composite[:, :, 2] = pred_undertext
    ax12.imshow(composite)
    ax12.set_title('Composite\n(Green=Over, Magenta=Under)', fontweight='bold')
    ax12.axis('off')
    
    plt.tight_layout()
    
    viz_path = os.path.join(RESULTS_DIR, "v2_training_results.png")
    plt.savefig(viz_path, dpi=200, bbox_inches='tight')
    print(f"✓ Visualization saved: {viz_path}")
    
    # Save high-res outputs
    overtext_path = os.path.join(RESULTS_DIR, "v2_overtext_output.tif")
    undertext_path = os.path.join(RESULTS_DIR, "v2_undertext_output.tif")
    dual_path = os.path.join(RESULTS_DIR, "v2_dual_output.tif")
    
    imwrite(overtext_path, pred_overtext.astype(np.float32))
    imwrite(undertext_path, pred_undertext.astype(np.float32))
    imwrite(dual_path, prediction.numpy().astype(np.float32))
    
    print(f"✓ Overtext saved: {overtext_path}")
    print(f"✓ Undertext saved: {undertext_path}")
    print(f"✓ Dual output saved: {dual_path}")
    
    plt.show()
    
    print("\n" + "=" * 70)
    print("V2 TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\nOutput files in: {RESULTS_DIR}")
    print(f"Best model in: {CHECKPOINT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    try:
        train()
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        print("\nTroubleshooting:")
        print("1. Run generate_all_targets.py first")
        print("2. Verify dataset path is correct")
        print("3. Check GPU memory if using CUDA")
