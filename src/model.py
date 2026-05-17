"""
ChronoScribe V3 — Residual Attention U-Net with Spectral Encoder
==================================================================
A U-Net variant designed specifically for multispectral palimpsest separation:
  - Spectral Encoder:  1×1 conv learns optimal band combinations (trainable PCA)
  - Residual blocks:   Skip connections within each double-conv for gradient flow
  - Attention gates:   Focus computation on text regions, suppress parchment
  - No sigmoid:        Raw regression output — clamp only at inference time

Author: ChronoScribe Project
Version: 3.0.0
"""

import torch
import torch.nn as nn


# ============================================================================
# BUILDING BLOCKS
# ============================================================================

class SpectralEncoder(nn.Module):
    """1×1 convolution to reduce spectral bands → learned features.

    This is equivalent to a per-pixel learned linear combination of all
    input bands — essentially a trainable PCA / band-selection layer.
    """

    def __init__(self, in_bands: int, out_features: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_bands, out_features, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_features),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class ResidualDoubleConv(nn.Module):
    """Double 3×3 convolution with a residual (skip) connection.

    Architecture:
        x → Conv3×3 → BN → ReLU → Conv3×3 → BN → + → ReLU
        └───────────────── 1×1 proj (if needed) ──┘
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        # 1×1 projection if channel count changes
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x) + self.skip(x))


class AttentionGate(nn.Module):
    """Attention gate for skip connections.

    Learns to focus on text regions (high attention) and suppress
    background parchment (low attention).

    α = σ(ψ(ReLU(Wg·g + Wx·x)))
    output = x * α
    """

    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


# ============================================================================
# FULL MODEL
# ============================================================================

class ResidualAttentionUNet(nn.Module):
    """Residual Attention U-Net for palimpsest layer separation.

    Input:  (B, n_bands, H, W)   — multispectral cube
    Output: (B, n_out, H, W)     — separated layers (overtext + undertext)

    Architecture:
        SpectralEncoder(n_bands → 64)
        Encoder: ResConv64 → ResConv128 → ResConv256 → ResConv512 → ResConv1024
        Decoder: Up+Att+ResConv × 4
        Output:  Conv1×1 → n_out channels (no activation)
    """

    def __init__(self, n_spectral_bands: int, n_output_channels: int = 2):
        super().__init__()

        # Spectral encoder: n_bands → 64
        self.spectral_enc = SpectralEncoder(n_spectral_bands, 64)

        # Encoder path
        self.enc1 = ResidualDoubleConv(64, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResidualDoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResidualDoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ResidualDoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResidualDoubleConv(512, 1024),
            nn.Dropout2d(0.1),
        )

        # Decoder path
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.att4 = AttentionGate(F_g=512, F_l=512, F_int=256)
        self.dec4 = ResidualDoubleConv(1024, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.att3 = AttentionGate(F_g=256, F_l=256, F_int=128)
        self.dec3 = ResidualDoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.att2 = AttentionGate(F_g=128, F_l=128, F_int=64)
        self.dec2 = ResidualDoubleConv(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.att1 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.dec1 = ResidualDoubleConv(128, 64)

        # Output: 1×1 conv, NO activation (raw regression)
        self.outc = nn.Conv2d(64, n_output_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Spectral encoding
        x = self.spectral_enc(x)

        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        # Bottleneck
        b = self.bottleneck(self.pool4(e4))

        # Decoder with attention-gated skip connections
        d4 = self.up4(b)
        e4 = self.att4(g=d4, x=e4)
        d4 = self.dec4(torch.cat([e4, d4], dim=1))

        d3 = self.up3(d4)
        e3 = self.att3(g=d3, x=e3)
        d3 = self.dec3(torch.cat([e3, d3], dim=1))

        d2 = self.up2(d3)
        e2 = self.att2(g=d2, x=e2)
        d2 = self.dec2(torch.cat([e2, d2], dim=1))

        d1 = self.up1(d2)
        e1 = self.att1(g=d1, x=e1)
        d1 = self.dec1(torch.cat([e1, d1], dim=1))

        # Output — raw regression, no sigmoid
        return self.outc(d1)

    def count_parameters(self) -> int:
        """Total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def inference_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with clamping for inference (not training)."""
        return torch.clamp(self.forward(x), 0.0, 1.0)


# ============================================================================
# TEST
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("MODEL SELF-TEST")
    print("=" * 60)

    model = ResidualAttentionUNet(n_spectral_bands=39, n_output_channels=2)
    print(f"Parameters: {model.count_parameters():,}")

    x = torch.randn(1, 39, 256, 256)
    with torch.no_grad():
        y = model(x)

    print(f"Input:  {tuple(x.shape)}")
    print(f"Output: {tuple(y.shape)}")
    print(f"Output range: [{y.min():.4f}, {y.max():.4f}]")

    # Inference mode
    y_inf = model.inference_forward(x)
    print(f"Inference output range: [{y_inf.min():.4f}, {y_inf.max():.4f}]")
    print("✓ Self-test passed")
