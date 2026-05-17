"""
ChronoScribe V3 — Multi-Folio Training with Mixed Precision
=============================================================
Train the Residual Attention U-Net on all available Dante folios:
  - 80/10/10 train/val/test split (seeded, persisted)
  - Patch-based training at native resolution
  - FP16 mixed precision for 8 GB VRAM
  - Gradient accumulation (effective batch = 4)
  - Cosine annealing LR + early stopping
  - Graceful Ctrl+C with checkpoint save
  - Full resume support

Author: ChronoScribe Project
Version: 3.0.0
"""

import os
import gc
import json
import sys
import signal
import random
import argparse

import torch
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torchvision.transforms import functional as TF
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from tifffile import imwrite

from config import (
    DATA_ROOT, TARGETS_DIR, CHECKPOINT_DIR, RESULTS_DIR,
    DEVICE, PATCH_SIZE, EPOCHS, LEARNING_RATE, GRAD_ACCUM,
    BATCH_SIZE, CHECKPOINT_EVERY, EARLY_STOP_PATIENCE,
    VAL_RATIO, TEST_RATIO, SEED, N_OUTPUT_CHANNELS,
)
from model import ResidualAttentionUNet
from losses import CombinedLoss
from data_loader import (
    get_folios_with_targets,
    load_msi_cube,
    load_targets,
    extract_random_patches,
)


# ============================================================================
# DATA SPLIT
# ============================================================================

def split_folios(
    folios: list[str],
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
    split_file: str | None = None,
) -> dict[str, list[str]]:
    """Split folios into train/val/test, persisting to JSON for reproducibility."""
    if split_file and os.path.exists(split_file):
        with open(split_file, "r") as f:
            saved = json.load(f)
        saved_all = sorted(saved.get("train", []) + saved.get("val", []) + saved.get("test", []))
        if saved_all == sorted(folios):
            print(f"   Loaded existing split from {os.path.basename(split_file)}")
            return saved
        print(f"   ⚠ Folio set changed — creating new split")

    rng = random.Random(seed)
    shuffled = list(folios)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_test = max(1, int(n * test_ratio))
    n_val  = max(1, int(n * val_ratio))
    n_train = n - n_val - n_test

    split = {
        "train": sorted(shuffled[:n_train]),
        "val":   sorted(shuffled[n_train:n_train + n_val]),
        "test":  sorted(shuffled[n_train + n_val:]),
        "seed":  seed,
    }

    if split_file:
        os.makedirs(os.path.dirname(split_file) or ".", exist_ok=True)
        with open(split_file, "w") as f:
            json.dump(split, f, indent=2)
        print(f"   Saved split to {os.path.basename(split_file)}")

    return split


# ============================================================================
# VALIDATION
# ============================================================================

def compute_val_loss(
    model, criterion, val_folios, data_root, targets_dir, n_bands, patch_size, device,
):
    """Average loss on validation folios (no gradient)."""
    model.eval()
    total_loss = 0.0
    total_ssim = 0.0
    n_patches = 0

    with torch.no_grad():
        for folio in val_folios:
            cube = load_msi_cube(
                os.path.join(data_root, folio), target_bands=n_bands
            )[0]
            tgt = load_targets(folio, targets_dir)
            if cube is None or tgt is None:
                continue
            if tgt.shape[1:] != cube.shape[1:]:
                tgt = TF.resize(tgt, list(cube.shape[1:]), antialias=True)

            _, H, W = cube.shape
            for y in range(0, H - patch_size + 1, patch_size):
                for x in range(0, W - patch_size + 1, patch_size):
                    p_in = cube[:, y:y+patch_size, x:x+patch_size].unsqueeze(0).to(device)
                    p_tg = tgt[:, y:y+patch_size, x:x+patch_size].unsqueeze(0).to(device)

                    with autocast("cuda"):
                        out = model(p_in)
                        loss, comps = criterion(out, p_tg)

                    # Skip NaN/Inf patches
                    loss_val = loss.item()
                    if not (np.isnan(loss_val) or np.isinf(loss_val)):
                        total_loss += loss_val
                        total_ssim += comps["ssim"]
                        n_patches += 1
                    del p_in, p_tg, out, loss

            del cube, tgt
            gc.collect()
            torch.cuda.empty_cache()

    model.train()
    n = max(1, n_patches)
    return total_loss / n, total_ssim / n


# ============================================================================
# MAIN TRAINING
# ============================================================================

def train(args):
    data_root     = args.data_root
    targets_dir   = args.targets_dir
    checkpoint_dir = args.checkpoint_dir
    results_dir   = args.results_dir
    patch_size    = args.patch_size
    grad_accum    = args.grad_accum
    lr            = args.lr

    print("=" * 70)
    print("CHRONOSCRIBE V3 — TRAINING")
    print("=" * 70)
    print(f"  Device:        {DEVICE}")
    print(f"  Data Root:     {data_root}")
    print(f"  Targets:       {targets_dir}")
    print(f"  Patch Size:    {patch_size}×{patch_size}")
    print(f"  Effective BS:  {BATCH_SIZE * grad_accum}")
    print(f"  LR:            {lr}")
    print(f"  Epochs:        {args.epochs}")
    print(f"  Early Stop:    patience={args.patience}")
    print("=" * 70)

    if not os.path.isdir(data_root):
        print(f"❌ Data root not found: {data_root}")
        return
    if not os.path.exists(targets_dir):
        print(f"❌ Targets not found: {targets_dir}")
        print("   Run: python targets.py first!")
        return

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # --- Discover folios ---
    print("\n[1/5] Finding folios...")
    folios = get_folios_with_targets(data_root, targets_dir)
    if not folios:
        print("❌ No folios with targets found!")
        return
    print(f"   ✓ {len(folios)} folios with targets")

    # --- Split ---
    split_file = os.path.join(checkpoint_dir, "data_split.json")
    split = split_folios(folios, args.val_ratio, args.test_ratio, args.seed, split_file)
    train_f, val_f, test_f = split["train"], split["val"], split["test"]
    print(f"   Train: {len(train_f)}  Val: {len(val_f)} {val_f}  Test: {len(test_f)} {test_f}")

    # --- Determine n_bands ---
    sample = load_msi_cube(os.path.join(data_root, folios[0]))[0]
    n_bands = sample.shape[0]
    native_res = (sample.shape[1], sample.shape[2])
    del sample; gc.collect()
    print(f"   ✓ Bands: {n_bands}  Native: {native_res[0]}×{native_res[1]}")

    # --- Model ---
    print("\n[2/5] Initialising Residual Attention U-Net...")
    model = ResidualAttentionUNet(n_bands, N_OUTPUT_CHANNELS).to(DEVICE)
    print(f"   ✓ Parameters: {model.count_parameters():,}")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = CombinedLoss().to(DEVICE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler("cuda")

    # --- Resume ---
    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    train_losses, val_losses = [], []

    if args.resume:
        latest = os.path.join(checkpoint_dir, "latest.pth")
        if os.path.exists(latest):
            ckpt = torch.load(latest, map_location=DEVICE)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            train_losses = ckpt.get("train_losses", [])
            val_losses = ckpt.get("val_losses", [])
            patience_counter = ckpt.get("patience_counter", 0)
            start_epoch = ckpt["epoch"] + 1
            print(f"   ✓ Resumed from epoch {start_epoch} (best_val={best_val_loss:.6f})")
        else:
            print(f"   ⚠ No checkpoint at {latest}, starting fresh")

    # Patches per folio
    patches_per = max(100, (native_res[0] // patch_size) * (native_res[1] // patch_size))

    # --- Interrupt handler ---
    interrupted = False
    def _sigint(signum, frame):
        nonlocal interrupted
        if interrupted:
            print("\n⚡ Force quit.")
            sys.exit(1)
        interrupted = True
        print("\n⏸ Ctrl+C — finishing epoch and saving...")
    original = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _sigint)

    # --- Training loop ---
    print(f"\n[3/5] Training for {args.epochs} epochs (from {start_epoch + 1})...")
    print(f"   Patches/folio: {patches_per}")
    print("=" * 70)

    try:
        for epoch in range(start_epoch, args.epochs):
            if interrupted:
                break

            model.train()
            epoch_loss = 0.0
            epoch_ssim = 0.0
            n_updates = 0

            order = list(train_f)
            random.shuffle(order)

            pbar = tqdm(order, desc=f"Epoch {epoch+1}/{args.epochs}", leave=False)
            for folio in pbar:
                if interrupted:
                    break

                folio_path = os.path.join(data_root, folio)
                cube = load_msi_cube(folio_path, target_bands=n_bands)[0]
                tgt = load_targets(folio, targets_dir)
                if cube is None or tgt is None:
                    continue
                if tgt.shape[1:] != cube.shape[1:]:
                    tgt = TF.resize(tgt, list(cube.shape[1:]), antialias=True)

                patches_in, patches_tg = extract_random_patches(
                    cube, tgt, patch_size, patches_per, augment=True
                )
                del cube, tgt; gc.collect()

                optimizer.zero_grad()
                accum_loss = 0.0
                n_accum_in_window = 0  # Track actual backward passes

                for i, (p_in, p_tg) in enumerate(zip(patches_in, patches_tg)):
                    p_in = p_in.unsqueeze(0).to(DEVICE)
                    p_tg = p_tg.unsqueeze(0).to(DEVICE)

                    with autocast("cuda"):
                        out = model(p_in)
                        loss, comps = criterion(out, p_tg)
                        loss = loss / grad_accum

                    # Skip NaN batches to prevent cascade
                    if torch.isnan(loss) or torch.isinf(loss):
                        del p_in, p_tg, out, loss
                        continue

                    scaler.scale(loss).backward()
                    accum_loss += loss.item() * grad_accum
                    epoch_ssim += comps["ssim"]
                    n_updates += 1
                    n_accum_in_window += 1

                    if (i + 1) % grad_accum == 0:
                        if n_accum_in_window > 0:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                            scaler.step(optimizer)
                            scaler.update()
                        optimizer.zero_grad()
                        n_accum_in_window = 0

                    del p_in, p_tg, out, loss

                # Flush remaining gradients
                if n_accum_in_window > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                folio_loss = accum_loss / max(1, len(patches_in))
                epoch_loss += folio_loss
                pbar.set_postfix(loss=f"{folio_loss:.5f}")

                del patches_in, patches_tg
                gc.collect()
                torch.cuda.empty_cache()

            scheduler.step()

            avg_train = epoch_loss / max(1, len(order))
            avg_ssim  = epoch_ssim / max(1, n_updates)
            train_losses.append(avg_train)

            # --- Validation ---
            val_loss, val_ssim = compute_val_loss(
                model, criterion, val_f, data_root, targets_dir, n_bands, patch_size, DEVICE
            )
            val_losses.append(val_loss)

            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch+1:3d} | "
                f"Train: {avg_train:.5f}  SSIM: {avg_ssim:.4f} | "
                f"Val: {val_loss:.5f}  SSIM: {val_ssim:.4f} | "
                f"LR: {lr_now:.2e}"
            )

            # --- Best model ---
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                _save_checkpoint(
                    os.path.join(checkpoint_dir, "best.pth"),
                    epoch, model, optimizer, scheduler, scaler,
                    best_val_loss, n_bands, train_losses, val_losses, patience_counter,
                )
                print(f"   ★ New best val loss: {best_val_loss:.6f}")
            else:
                patience_counter += 1

            # --- Periodic + latest checkpoint ---
            _save_checkpoint(
                os.path.join(checkpoint_dir, "latest.pth"),
                epoch, model, optimizer, scheduler, scaler,
                best_val_loss, n_bands, train_losses, val_losses, patience_counter,
            )
            if (epoch + 1) % args.checkpoint_every == 0:
                _save_checkpoint(
                    os.path.join(checkpoint_dir, f"epoch_{epoch+1}.pth"),
                    epoch, model, optimizer, scheduler, scaler,
                    best_val_loss, n_bands, train_losses, val_losses, patience_counter,
                )

            # --- Early stopping ---
            if patience_counter >= args.patience:
                print(f"\n⏹ Early stopping — val loss not improved for {args.patience} epochs")
                break

    finally:
        signal.signal(signal.SIGINT, original)

    # --- Post-training ---
    print(f"\n[4/5] Training complete. Best val loss: {best_val_loss:.6f}")

    # Load best model for test evaluation
    best_path = os.path.join(checkpoint_dir, "best.pth")
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])

    # Test-set evaluation
    if test_f:
        print("\n[5/5] Evaluating on test set...")
        test_loss, test_ssim = compute_val_loss(
            model, criterion, test_f, data_root, targets_dir, n_bands, patch_size, DEVICE
        )
        print(f"   Test loss: {test_loss:.6f}  SSIM: {test_ssim:.4f}")

        with open(os.path.join(results_dir, "test_metrics.json"), "w") as f:
            json.dump({"test_loss": test_loss, "test_ssim": test_ssim, "test_folios": test_f}, f, indent=2)

    # --- Training curves ---
    _plot_training_curves(train_losses, val_losses, results_dir)
    print(f"\n✓ All done. Checkpoints: {checkpoint_dir}")


def _save_checkpoint(path, epoch, model, optimizer, scheduler, scaler, best_val, n_bands, t_losses, v_losses, patience):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_loss": best_val,
        "n_spectral_bands": n_bands,
        "train_losses": t_losses,
        "val_losses": v_losses,
        "patience_counter": patience,
    }, path)


def _plot_training_curves(train_losses, val_losses, results_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(train_losses, label="Train", color="#2E86AB")
    ax1.plot(val_losses, label="Val", color="#DC3545")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(train_losses, label="Train", color="#2E86AB")
    ax2.plot(val_losses, label="Val", color="#DC3545")
    ax2.set_yscale("log")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss (log)")
    ax2.set_title("Loss (Log Scale)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="ChronoScribe V3 — Train")
    p.add_argument("--data-root", default=DATA_ROOT)
    p.add_argument("--targets-dir", default=TARGETS_DIR)
    p.add_argument("--checkpoint-dir", default=CHECKPOINT_DIR)
    p.add_argument("--results-dir", default=RESULTS_DIR)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--lr", type=float, default=LEARNING_RATE)
    p.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    p.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    p.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY)
    p.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    p.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    p.add_argument("--test-ratio", type=float, default=TEST_RATIO)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
