"""
ChronoScribe V3 — Advanced Combined Loss Function
===================================================
Multi-component loss for palimpsest layer separation:
  - MSE:         Per-pixel accuracy
  - 1 − SSIM:    Structural similarity (luminance, contrast, structure)
  - L1 Edge:     Sobel-gradient edge preservation (normalized)
  - L1:          Sharpness (prevents blurry outputs)

All computations forced to FP32 for numerical stability with mixed precision.

Author: ChronoScribe Project
Version: 3.0.1
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LOSS_MSE_WEIGHT, LOSS_SSIM_WEIGHT, LOSS_EDGE_WEIGHT, LOSS_L1_WEIGHT


# ============================================================================
# SSIM (forced FP32)
# ============================================================================

def _gaussian_kernel_1d(size: int, sigma: float) -> torch.Tensor:
    """1-D Gaussian kernel."""
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _gaussian_kernel_2d(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """2-D Gaussian kernel for SSIM window."""
    g1d = _gaussian_kernel_1d(size, sigma)
    g2d = g1d.unsqueeze(1) * g1d.unsqueeze(0)
    return g2d.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)


def ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    C1: float = 0.01 ** 2,
    C2: float = 0.03 ** 2,
) -> torch.Tensor:
    """Compute mean SSIM between pred and target.

    Forced to FP32 to avoid FP16 overflow in intermediate products.
    Operates per-channel and averages.  Values in [0, 1] where 1 = perfect.
    """
    # Force FP32 — SSIM intermediate products overflow in FP16
    pred = pred.float()
    target = target.float()

    kernel = _gaussian_kernel_2d(window_size, sigma=1.5).to(pred.device)

    n_channels = pred.shape[1]
    total_ssim = 0.0

    for c in range(n_channels):
        p = pred[:, c:c+1]
        t = target[:, c:c+1]

        mu_p = F.conv2d(p, kernel, padding=window_size // 2)
        mu_t = F.conv2d(t, kernel, padding=window_size // 2)

        mu_p_sq = mu_p ** 2
        mu_t_sq = mu_t ** 2
        mu_pt   = mu_p * mu_t

        sigma_p_sq = F.conv2d(p * p, kernel, padding=window_size // 2) - mu_p_sq
        sigma_t_sq = F.conv2d(t * t, kernel, padding=window_size // 2) - mu_t_sq
        sigma_pt   = F.conv2d(p * t, kernel, padding=window_size // 2) - mu_pt

        # Clamp variance to avoid negative values from numerical errors
        sigma_p_sq = torch.clamp(sigma_p_sq, min=0)
        sigma_t_sq = torch.clamp(sigma_t_sq, min=0)

        numerator   = (2 * mu_pt + C1) * (2 * sigma_pt + C2)
        denominator = (mu_p_sq + mu_t_sq + C1) * (sigma_p_sq + sigma_t_sq + C2)

        ssim_map = numerator / denominator
        total_ssim += ssim_map.mean()

    return total_ssim / n_channels


# ============================================================================
# EDGE LOSS (SOBEL) — normalized
# ============================================================================

class SobelEdgeLoss(nn.Module):
    """L1 loss on Sobel-filtered gradients — preserves text stroke edges.

    The Sobel kernels have coefficients [-2, 2] so outputs are scaled ~4×
    relative to the input range.  We divide by 4 to normalize the gradient
    magnitude back to approximately the same scale as the pixel values.
    """

    def __init__(self):
        super().__init__()
        # Normalized Sobel: divide by 4 so max output ≈ input range
        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 4.0
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 4.0
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Force FP32
        pred = pred.float()
        target = target.float()

        total = 0.0
        for c in range(pred.shape[1]):
            p = pred[:, c:c+1]
            t = target[:, c:c+1]

            p_gx = F.conv2d(p, self.sobel_x, padding=1)
            p_gy = F.conv2d(p, self.sobel_y, padding=1)
            t_gx = F.conv2d(t, self.sobel_x, padding=1)
            t_gy = F.conv2d(t, self.sobel_y, padding=1)

            total += F.l1_loss(p_gx, t_gx) + F.l1_loss(p_gy, t_gy)

        return total / pred.shape[1]


# ============================================================================
# COMBINED LOSS
# ============================================================================

class CombinedLoss(nn.Module):
    """Multi-component loss optimised for palimpsest text separation.

    Total = w_mse × MSE + w_ssim × (1 − SSIM) + w_edge × EdgeL1 + w_l1 × L1

    All components computed in FP32. The total loss is returned in FP32 and
    autocast will handle the cast back for the backward pass.
    """

    def __init__(
        self,
        w_mse:  float = LOSS_MSE_WEIGHT,
        w_ssim: float = LOSS_SSIM_WEIGHT,
        w_edge: float = LOSS_EDGE_WEIGHT,
        w_l1:   float = LOSS_L1_WEIGHT,
    ):
        super().__init__()
        self.w_mse  = w_mse
        self.w_ssim = w_ssim
        self.w_edge = w_edge
        self.w_l1   = w_l1

        self.mse_fn  = nn.MSELoss()
        self.l1_fn   = nn.L1Loss()
        self.edge_fn = SobelEdgeLoss()

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute combined loss in FP32.

        Returns:
            (total_loss, components_dict)
            components_dict has keys: 'mse', 'ssim', 'edge', 'l1', 'total'
        """
        # Force everything to FP32 for stability
        pred32 = pred.float()
        target32 = target.float()

        mse_loss  = self.mse_fn(pred32, target32)
        ssim_val  = ssim(pred32, target32)
        ssim_loss = 1.0 - ssim_val
        edge_loss = self.edge_fn(pred32, target32)
        l1_loss   = self.l1_fn(pred32, target32)

        total = (
            self.w_mse  * mse_loss
            + self.w_ssim * ssim_loss
            + self.w_edge * edge_loss
            + self.w_l1   * l1_loss
        )

        components = {
            "mse":  mse_loss.item(),
            "ssim": ssim_val.item(),
            "edge": edge_loss.item(),
            "l1":   l1_loss.item(),
            "total": total.item(),
        }

        return total, components


# ============================================================================
# TEST
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("LOSS SELF-TEST")
    print("=" * 60)

    criterion = CombinedLoss()

    pred   = torch.rand(1, 2, 256, 256)
    target = torch.rand(1, 2, 256, 256)

    loss, comps = criterion(pred, target)
    print(f"Total loss: {loss.item():.6f}")
    for k, v in comps.items():
        print(f"  {k:6s}: {v:.6f}")

    # Test with FP16 inputs (simulates autocast)
    pred16   = pred.half()
    target16 = target.half()
    loss16, comps16 = criterion(pred16, target16)
    print(f"\nFP16 inputs — total: {loss16.item():.6f} (dtype={loss16.dtype})")
    for k, v in comps16.items():
        print(f"  {k:6s}: {v:.6f}")

    # Test with identical inputs (should give ~0 loss, SSIM ~1)
    loss_same, comps_same = criterion(target, target)
    print(f"\nSame input — total: {loss_same.item():.6f}, SSIM: {comps_same['ssim']:.6f}")

    # Verify no NaN
    assert not torch.isnan(loss), "NaN in loss!"
    assert not torch.isnan(loss16), "NaN in FP16 loss!"
    print("✓ Self-test passed (both FP32 and FP16 inputs stable)")
