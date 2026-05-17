import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """
    Standard U-Net double convolution block:
    Conv -> BatchNorm -> ReLU -> Conv -> BatchNorm -> ReLU
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class ChronoScribeUNet(nn.Module):
    """
    U-Net architecture for multispectral palimpsest separation.
    
    Encoder-decoder structure with skip connections for preserving
    spatial details while learning spectral unmixing patterns.
    """
    
    def __init__(self, n_spectral_bands, n_output_channels=1):
        """
        Args:
            n_spectral_bands: Number of input MSI channels (e.g., 39)
            n_output_channels: Number of output channels (1 for grayscale separation)
        """
        super().__init__()
        
        # Encoder (downsampling path)
        self.inc = DoubleConv(n_spectral_bands, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        
        # Bottleneck
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))
        
        # Decoder (upsampling path)
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(1024, 512)  # 1024 = 512 (skip) + 512 (upsampled)
        
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(512, 256)   # 512 = 256 (skip) + 256 (upsampled)
        
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(256, 128)   # 256 = 128 (skip) + 128 (upsampled)
        
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(128, 64)    # 128 = 64 (skip) + 64 (upsampled)
        
        # Output layer
        self.outc = nn.Conv2d(64, n_output_channels, kernel_size=1)

    def forward(self, x):
        # Encoder with skip connections
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Decoder with skip connections
        x = self.up1(x5)
        x = torch.cat([x4, x], dim=1)  # Skip connection
        x = self.conv1(x)
        
        x = self.up2(x)
        x = torch.cat([x3, x], dim=1)
        x = self.conv2(x)
        
        x = self.up3(x)
        x = torch.cat([x2, x], dim=1)
        x = self.conv3(x)
        
        x = self.up4(x)
        x = torch.cat([x1, x], dim=1)
        x = self.conv4(x)
        
        # Sigmoid activation for [0, 1] output range
        return torch.sigmoid(self.outc(x))
    
    def count_parameters(self):
        """Returns total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CombinedLoss(nn.Module):
    """
    Hybrid loss combining MSE (smooth) and L1 (sharp edges).
    Better for text separation than pure MSE.
    """
    def __init__(self, mse_weight=0.7, l1_weight=0.3):
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.mse_weight = mse_weight
        self.l1_weight = l1_weight
    
    def forward(self, pred, target):
        return self.mse_weight * self.mse(pred, target) + \
               self.l1_weight * self.l1(pred, target)


# --- TEST BLOCK ---
if __name__ == "__main__":
    print("="*60)
    print("CHRONOSCRIBE U-NET ARCHITECTURE TEST")
    print("="*60)
    
    # Test with typical Dante MSI dimensions
    n_bands = 39
    batch_size = 2
    img_size = 512
    
    model = ChronoScribeUNet(n_spectral_bands=n_bands, n_output_channels=1)
    
    print(f"\nModel Configuration:")
    print(f"  Input Channels: {n_bands}")
    print(f"  Output Channels: 1 (grayscale)")
    print(f"  Total Parameters: {model.count_parameters():,}")
    
    # Test forward pass
    dummy_input = torch.randn(batch_size, n_bands, img_size, img_size)
    print(f"\nTest Input Shape: {dummy_input.shape}")
    
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"Output Shape: {output.shape}")
    print(f"Output Range: [{output.min():.4f}, {output.max():.4f}]")
    
    # Verify output is in valid range
    assert output.min() >= 0 and output.max() <= 1, "Output not in [0,1] range!"
    assert output.shape == (batch_size, 1, img_size, img_size), "Shape mismatch!"
    
    print("\n✓ Architecture test passed!")
    
    # Test loss function
    print("\nTesting Combined Loss:")
    criterion = CombinedLoss()
    dummy_target = torch.randn(batch_size, 1, img_size, img_size).sigmoid()
    loss = criterion(output, dummy_target)
    print(f"  Sample Loss Value: {loss.item():.6f}")
    print("\n✓ Loss function test passed!")