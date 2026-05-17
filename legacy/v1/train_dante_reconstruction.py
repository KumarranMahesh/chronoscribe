import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

from dante_loader import DanteMSIDataset
from model import ChronoScribeUNet

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_ROOT = r"C:\Dante Palimpsest for Kumarran"
FOLIO_NAME = "Dante_004v_reshoot"
IMG_SIZE = (512, 512)
EPOCHS = 300
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_reconstruction():
    """
    Proof-of-concept: Train U-Net to reconstruct one spectral band from others.
    This validates that the pipeline and model architecture work correctly.
    """
    print("="*70)
    print("DANTE MSI RECONSTRUCTION TRAINING")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Folio: {FOLIO_NAME}")
    print(f"Epochs: {EPOCHS}")
    print("="*70)

    # Load MSI data
    print("\nLoading multispectral data...")
    dataset = DanteMSIDataset(DATA_ROOT, FOLIO_NAME, img_size=IMG_SIZE)
    full_cube = dataset.load_cube()
    
    n_bands = full_cube.shape[0]
    print(f"✓ Loaded {n_bands} spectral bands")
    
    # Task: Use first N-1 bands to predict the last band
    # This is self-supervised learning to validate the architecture
    input_cube = full_cube[:-1, :, :].unsqueeze(0).to(DEVICE)    # (1, n-1, H, W)
    target_band = full_cube[-1, :, :].unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1, 1, H, W)
    
    print(f"\nInput shape: {input_cube.shape}")
    print(f"Target shape: {target_band.shape}")

    # Initialize model
    model = ChronoScribeUNet(
        n_spectral_bands=n_bands-1,
        n_output_channels=1
    ).to(DEVICE)
    
    print(f"\nModel parameters: {model.count_parameters():,}")
    
    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=50, factor=0.5
    )
    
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
        output = model(input_cube)
        loss = criterion(output, target_band)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Record loss
        loss_val = loss.item()
        losses.append(loss_val)
        
        # Update learning rate
        scheduler.step(loss_val)
        
        # Update progress bar
        progress_bar.set_postfix({'loss': f'{loss_val:.6f}'})
        
        # Save best model
        if loss_val < best_loss:
            best_loss = loss_val
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), "checkpoints/reconstruction_best.pth")
    
    print(f"\n✓ Training complete! Best loss: {best_loss:.6f}")
    
    # Evaluation
    print("\n" + "="*70)
    print("EVALUATION")
    print("="*70)
    
    model.eval()
    with torch.no_grad():
        prediction = model(input_cube).cpu().squeeze()
        target_cpu = target_band.cpu().squeeze()
    
    # Calculate metrics
    mse = torch.mean((prediction - target_cpu) ** 2).item()
    mae = torch.mean(torch.abs(prediction - target_cpu)).item()
    
    print(f"Final MSE: {mse:.6f}")
    print(f"Final MAE: {mae:.6f}")
    
    # Visualization
    print("\nGenerating visualizations...")
    
    fig = plt.figure(figsize=(15, 10))
    
    # Loss curve
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(losses, linewidth=1)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE Loss')
    ax1.set_title('Training Loss Curve')
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Loss curve (zoomed)
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(losses[50:], linewidth=1)  # Skip first 50 epochs
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MSE Loss')
    ax2.set_title('Training Loss (After Epoch 50)')
    ax2.grid(True, alpha=0.3)
    
    # Target band
    ax3 = plt.subplot(2, 2, 3)
    im1 = ax3.imshow(target_cpu.numpy(), cmap='gray', vmin=0, vmax=1)
    ax3.set_title(f'Ground Truth (Band {n_bands})')
    ax3.axis('off')
    plt.colorbar(im1, ax=ax3, fraction=0.046)
    
    # Predicted band
    ax4 = plt.subplot(2, 2, 4)
    im2 = ax4.imshow(prediction.numpy(), cmap='gray', vmin=0, vmax=1)
    ax4.set_title('U-Net Prediction')
    ax4.axis('off')
    plt.colorbar(im2, ax=ax4, fraction=0.046)
    
    plt.tight_layout()
    
    # Save results
    os.makedirs("results", exist_ok=True)
    save_path = "results/reconstruction_training.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Results saved to: {save_path}")
    plt.show()
    
    print("\n" + "="*70)
    print("SUCCESS!")
    print("="*70)
    print("\nNext Steps:")
    print("1. If results look good, proceed to separation training")
    print("2. Run: python train_dante_separation.py")
    print("="*70)


if __name__ == "__main__":
    try:
        train_reconstruction()
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure dante_loader.py and model.py are working")
        print("2. Verify CUDA is available if using GPU")
        print("3. Check that folio data loaded correctly")
        raise