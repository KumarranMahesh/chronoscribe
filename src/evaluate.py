"""
ChronoScribe V3 — Evaluation & Quality Assessment
====================================================
Quantitative evaluation on test-set folios + visual comparisons.

Author: ChronoScribe Project
Version: 3.0.0
"""

import os
import json
import argparse

import torch
import numpy as np
from tifffile import imread
import matplotlib.pyplot as plt

from config import DATA_ROOT, TARGETS_DIR, CHECKPOINT_DIR, RESULTS_DIR, DEVICE, N_OUTPUT_CHANNELS
from model import ResidualAttentionUNet
from data_loader import load_msi_cube, load_targets
from inference import infer_full_resolution
from losses import ssim


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio."""
    mse = np.mean((pred - target) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(10 * np.log10(1.0 / mse))


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - target)))


def compute_ssim(pred: np.ndarray, target: np.ndarray) -> float:
    """SSIM using our losses.py implementation."""
    p = torch.from_numpy(pred).unsqueeze(0).unsqueeze(0)
    t = torch.from_numpy(target).unsqueeze(0).unsqueeze(0)
    return ssim(p, t).item()


def evaluate_folio(
    folio_name: str, model, n_bands: int, data_root: str, targets_dir: str,
    output_dir: str, device, patch_size: int = 256, stride: int = 32,
) -> dict | None:
    """Evaluate model on a single folio against its pseudo-targets."""
    folio_path = os.path.join(data_root, folio_name)
    cube = load_msi_cube(folio_path, target_bands=n_bands)[0]
    tgt = load_targets(folio_name, targets_dir)

    if cube is None or tgt is None:
        return None

    from torchvision.transforms import functional as TF
    if tgt.shape[1:] != cube.shape[1:]:
        tgt = TF.resize(tgt, list(cube.shape[1:]), antialias=True)

    # Inference
    pred = infer_full_resolution(model, cube, patch_size, stride, device)

    pred_over  = pred[0].numpy()
    pred_under = pred[1].numpy()
    tgt_over   = tgt[0].numpy()
    tgt_under  = tgt[1].numpy()

    metrics = {
        "folio": folio_name,
        "overtext_psnr":  psnr(pred_over, tgt_over),
        "overtext_ssim":  compute_ssim(pred_over, tgt_over),
        "overtext_mae":   mae(pred_over, tgt_over),
        "undertext_psnr": psnr(pred_under, tgt_under),
        "undertext_ssim": compute_ssim(pred_under, tgt_under),
        "undertext_mae":  mae(pred_under, tgt_under),
    }

    # Visualisation
    folio_out = os.path.join(output_dir, folio_name)
    os.makedirs(folio_out, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    titles = [
        ["Target Overtext (PC1)", "Predicted Overtext", "Error (Overtext)"],
        ["Target Undertext (Quo)", "Predicted Undertext", "Error (Undertext)"],
    ]
    images = [
        [tgt_over, pred_over, np.abs(pred_over - tgt_over)],
        [tgt_under, pred_under, np.abs(pred_under - tgt_under)],
    ]
    cmaps = [["gray", "gray", "hot"], ["gray", "gray", "hot"]]

    for r in range(2):
        for c_idx in range(3):
            ax = axes[r, c_idx]
            vmax = 0.3 if c_idx == 2 else 1.0
            ax.imshow(images[r][c_idx], cmap=cmaps[r][c_idx], vmin=0, vmax=vmax)
            ax.set_title(titles[r][c_idx])
            ax.axis("off")

    label = ("Overtext" if r == 0 else "Undertext")
    plt.suptitle(
        f"{folio_name}\n"
        f"Over PSNR={metrics['overtext_psnr']:.1f}dB  SSIM={metrics['overtext_ssim']:.4f}  |  "
        f"Under PSNR={metrics['undertext_psnr']:.1f}dB  SSIM={metrics['undertext_ssim']:.4f}",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(os.path.join(folio_out, "evaluation.png"), dpi=150, bbox_inches="tight")
    plt.close()

    return metrics


def main():
    parser = argparse.ArgumentParser(description="ChronoScribe V3 — Evaluate")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--targets-dir", default=TARGETS_DIR)
    parser.add_argument("--checkpoint", default=os.path.join(CHECKPOINT_DIR, "best.pth"))
    parser.add_argument("--output-dir", default=os.path.join(RESULTS_DIR, "evaluation"))
    parser.add_argument("--stride", type=int, default=32)
    args = parser.parse_args()

    print("=" * 70)
    print("CHRONOSCRIBE V3 — EVALUATION")
    print("=" * 70)

    # Load model
    ckpt = torch.load(args.checkpoint, map_location=DEVICE)
    n_bands = ckpt.get("n_spectral_bands", 39)
    model = ResidualAttentionUNet(n_bands, N_OUTPUT_CHANNELS).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  ✓ Model loaded (epoch {ckpt.get('epoch', '?')})")

    # Load test split
    split_file = 0
    # split_file = os.path.join(CHECKPOINT_DIR, "data_split.json")
    if os.path.exists(split_file):
        with open(split_file) as f:
            split = json.load(f)
        test_folios = split.get("test", [])
    else:
        print("  ⚠ No data_split.json — evaluating on all folios with targets")
        from data_loader import get_folios_with_targets
        test_folios = get_folios_with_targets(args.data_root, args.targets_dir)

    print(f"  Evaluating on {len(test_folios)} folios: {test_folios}\n")
    os.makedirs(args.output_dir, exist_ok=True)

    all_metrics = []
    for folio in test_folios:
        print(f"  → {folio}")
        m = evaluate_folio(
            folio, model, n_bands, args.data_root, args.targets_dir,
            args.output_dir, DEVICE, stride=args.stride,
        )
        if m:
            all_metrics.append(m)
            print(f"    PSNR: Over={m['overtext_psnr']:.1f}dB Under={m['undertext_psnr']:.1f}dB  "
                  f"SSIM: Over={m['overtext_ssim']:.4f} Under={m['undertext_ssim']:.4f}")

    # Summary
    if all_metrics:
        avg = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0] if k != "folio"}
        print("\n" + "=" * 70)
        print("AVERAGE METRICS")
        for k, v in avg.items():
            print(f"  {k:20s}: {v:.4f}")

        # Save
        report = {"per_folio": all_metrics, "average": avg}
        with open(os.path.join(args.output_dir, "evaluation_report.json"), "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nReport saved to: {args.output_dir}/evaluation_report.json")

    print("=" * 70)


if __name__ == "__main__":
    main()
