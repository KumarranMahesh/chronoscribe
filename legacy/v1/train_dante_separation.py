import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import numpy as np
from tifffile import imread, imwrite
from torchvision.transforms import functional as TF

from dante_loader import DanteMSIDataset
from model import ChronoScribeUNet, CombinedLoss

# ============================================================================
# CONFIGURATION - CHANGE THESE FOR YOUR SETUP
# ============================================================================
DATA_ROOT = r"C:\Dante Palimpsest for Kumarran"
FOLIO_NAME = "Dante_5r"

# CRITICAL: Update this to the best PCA component from generate_pca.py
# Options: _PC1.tif, _PC2.tif, _PC3.tif, or _Quotient.tif
TARGET_PATH = f"data/derived_targets/{FOLIO_NAME}_PC1.tif"

IMG_SIZE = (512, 512)
EPOCHS = 500  # Separation is harder than reconstruction
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Save checkpoints every N epochs
CHECKPOINT_INTERVAL = 100


def train_separation():
    """
    Main training function: Learn to separate palimpsest text layers
    from multispectral imagery using a supervised U-Net.
    """
    print("="*70)
    print("CHRONOSCRIBE PALIMPSEST SEPARATION TRAINING")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Folio: {FOLIO_NAME}")
    print(f"Target: {TARGET_PATH}")
    print(f"Epochs: {EPOCHS}")
    print("="*70)

    # Validate target exists
    if not os.path.exists(TARGET_PATH):
        raise FileNotFoundError(
            f"Target image not found: {TARGET_PATH}\n"
            f"Run generate_pca.py first to create separation targets!"
        )
    
    # Load input MSI cube
    print("\nLoading multispectral input...")
    dataset = DanteMSIDataset(DATA_ROOT, FOLIO_NAME, img_size=IMG_SIZE)
    msi_cube = dataset.load_cube()
    n_bands = msi_cube.shape[0]
    print(f"✓ Loaded {n_bands} spectral bands")
    
    # Load target separation image
    print(f"\nLoading target from: {TARGET_PATH}")
    target_img = imread(TARGET_PATH).astype(np.float32)
    
    # Resize target to match if needed
    if target_img.shape != IMG_SIZE:
        target_tensor = torch.from_numpy(target_img).unsqueeze(0)
        target_tensor = TF.resize(target_tensor, IMG_SIZE, antialias=True)
        target_img = target_tensor.squeeze().numpy()
    
    # Normalize target to [0, 1]
    target_min, target_max = target_img.min(), target_img.max()
    if target_max > target_min:
        target_img = (target_img - target_min) / (target_max - target_min)
    
    target_tensor = torch.from_numpy(target_img).unsqueeze(0)
    print(f"✓ Target shape: {target_tensor.shape}")
    print(f"  Value range: [{target_tensor.min():.3f}, {target_tensor.max():.3f}]")
    
    # Prepare batches (single image, so batch size = 1)
    input_batch = msi_cube.unsqueeze(0).to(DEVICE)      # (1, n_bands, H, W)
    target_batch = target_tensor.unsqueeze(0).to(DEVICE)  # (1, 1, H, W)
    
    print(f"\nInput batch: {input_batch.shape}")
    print(f"Target batch: {target_batch.shape}")
    
    # Initialize model
    model = ChronoScribeUNet(
        n_spectral_bands=n_bands,
        n_output_channels=1
    ).to(DEVICE)
    
    print(f"\nModel parameters: {model.count_parameters():,}")
    
    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = CombinedLoss(mse_weight=0.7, l1_weight=0.3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=75, factor=0.5
    )
    
    # Create checkpoint directory
    os.makedirs("checkpoints", exist_ok=True)
    
    # Training loop
    print("\n" + "="*70)
    print("TRAINING")
    print("="*70)
    
    model.train()
    losses = []
    best_loss = float('inf')
    
    progress_bar = tqdm(range(EPOCHS), desc="Training")
    
    for epoch in progress_bar:
        optimizer.zero_grad()
        
        # Forward pass
        output = model(input_batch)
        loss = criterion(output, target_batch)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Record loss
        loss_val = loss.item()
        losses.append(loss_val)
        
        # Update learning rate
        scheduler.step(loss_val)
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': f'{loss_val:.6f}',
            'best': f'{best_loss:.6f}'
        })
        
        # Save best model
        if loss_val < best_loss:
            best_loss = loss_val
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
            }, "checkpoints/separation_best.pth")
        
        # Save periodic checkpoints
        if (epoch + 1) % CHECKPOINT_INTERVAL == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss_val,
            }, f"checkpoints/separation_epoch_{epoch+1}.pth")
    
    print(f"\n✓ Training complete! Best loss: {best_loss:.6f}")
    
    # Load best model for evaluation
    checkpoint = torch.load("checkpoints/separation_best.pth")
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded best model from epoch {checkpoint['epoch']}")
    
    # Evaluation
    print("\n" + "="*70)
    print("EVALUATION")
    print("="*70)
    
    model.eval()
    with torch.no_grad():
        prediction = model(input_batch).cpu().squeeze()
    
    target_cpu = target_batch.cpu().squeeze()
    
    # Calculate metrics
    mse = torch.mean((prediction - target_cpu) ** 2).item()
    mae = torch.mean(torch.abs(prediction - target_cpu)).item()
    
    # Structural similarity (simple correlation-based metric)
    pred_flat = prediction.flatten()
    target_flat = target_cpu.flatten()
    correlation = torch.corrcoef(torch.stack([pred_flat, target_flat]))[0, 1].item()
    
    print(f"Final MSE: {mse:.6f}")
    print(f"Final MAE: {mae:.6f}")
    print(f"Correlation: {correlation:.4f}")
    
    # Visualization
    print("\nGenerating visualizations...")
    
    fig = plt.figure(figsize=(18, 10))
    
    # Loss curves
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(losses, linewidth=1, color='#2E86AB')
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Loss', fontsize=11)
    ax1.set_title('Training Loss (Full)', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    ax2 = plt.subplot(2, 3, 2)
    window = max(50, EPOCHS // 5)
    ax2.plot(losses[window:], linewidth=1, color='#A23B72')
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Loss', fontsize=11)
    ax2.set_title(f'Training Loss (After Epoch {window})', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Metrics
    ax3 = plt.subplot(2, 3, 3)
    ax3.axis('off')
    metrics_text = f"""
    FINAL METRICS
    
    MSE Loss: {mse:.6f}
    MAE Loss: {mae:.6f}
    Correlation: {correlation:.4f}
    
    Best Epoch: {checkpoint['epoch']}
    Total Epochs: {EPOCHS}
    """
    ax3.text(0.1, 0.5, metrics_text, fontsize=11, verticalalignment='center',
             family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # Target image
    ax4 = plt.subplot(2, 3, 4)
    im1 = ax4.imshow(target_cpu.numpy(), cmap='gray', vmin=0, vmax=1)
    ax4.set_title('Target Separation\n(PCA/Quotient)', fontsize=12, fontweight='bold')
    ax4.axis('off')
    plt.colorbar(im1, ax=ax4, fraction=0.046)
    
    # Prediction
    ax5 = plt.subplot(2, 3, 5)
    im2 = ax5.imshow(prediction.numpy(), cmap='gray', vmin=0, vmax=1)
    ax5.set_title('U-Net Prediction\n(ChronoScribe Output)', fontsize=12, fontweight='bold')
    ax5.axis('off')
    plt.colorbar(im2, ax=ax5, fraction=0.046)
    
    # Difference map
    ax6 = plt.subplot(2, 3, 6)
    difference = torch.abs(prediction - target_cpu).numpy()
    im3 = ax6.imshow(difference, cmap='hot', vmin=0, vmax=0.3)
    ax6.set_title('Absolute Difference\n(Error Map)', fontsize=12, fontweight='bold')
    ax6.axis('off')
    plt.colorbar(im3, ax=ax6, fraction=0.046, label='Error')
    
    plt.tight_layout()
    
    # Save results
    os.makedirs("results", exist_ok=True)
    save_path = "results/separation_training.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"✓ Visualization saved to: {save_path}")
    
    # Save high-res prediction as TIFF
    pred_save_path = "results/separation_prediction.tif"
    imwrite(pred_save_path, prediction.numpy().astype(np.float32))
    print(f"✓ Prediction saved to: {pred_save_path}")
    
    plt.show()
    
    print("\n" + "="*70)
    print("SUCCESS!")
    print("="*70)
    print("\nNext Steps:")
    print("1. Examine the output in results/separation_training.png")
    print("2. If quality is good, run export_script.py for high-quality exports")
    print("3. Try different target files (PC2, PC3, Quotient) for comparison")
    print("4. For better results: increase EPOCHS or try different folios")
    print("="*70)


if __name__ == "__main__":
    try:
        train_separation()
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("\nTroubleshooting:")
        print("1. Run generate_pca.py first to create targets")
        print("2. Verify TARGET_PATH points to an existing file")
        print("3. Check CUDA availability if using GPU")
        print("4. Ensure all dependencies are installed")
        raise