"""
ChronoScribe V3 — Centralised Configuration
=============================================
All scripts import from this module. No more hardcoded paths.

Author: ChronoScribe Project
Version: 3.0.0
"""

import os
import torch

# ============================================================================
# PATHS
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Root of the Dante Palimpsest MSI dataset
# Set via environment variable or --data-root CLI argument
DATA_ROOT = os.environ.get("CHRONOSCRIBE_DATA_ROOT", "")
if not DATA_ROOT:
    # Provide a helpful error only when the path is actually needed at runtime
    DATA_ROOT = ""

# Output directories (relative to project root)
TARGETS_DIR = os.path.join(PROJECT_ROOT, "targets")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# ============================================================================
# DEVICE
# ============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# SPECTRAL BAND INDICES (0-indexed within the sorted M+W file list)
# ============================================================================
# These correspond to the wavelength positions after sorting all valid
# Reflectance (M) and Fluorescence (W) bands by (wavelength, band_number).
#
# Reflectance bands (M):
#   0: 365nm UV    4: 450nm RB (Blue)   17: 850nm IR   18: 940nm IR   19: 1050nm IR
#
# The exact indices are discovered dynamically by data_loader, but these
# wavelength windows are used for quotient target generation.
BLUE_WAVELENGTH_RANGE = (450, 490)   # nanometres
IR_WAVELENGTH_RANGE   = (850, 950)   # nanometres
UV_WAVELENGTH          = 365          # nanometres

# ============================================================================
# TRAINING HYPERPARAMETERS
# ============================================================================
PATCH_SIZE     = 256
EPOCHS         = 300
LEARNING_RATE  = 3e-4
GRAD_ACCUM     = 4       # Effective batch size = BATCH_SIZE × GRAD_ACCUM
BATCH_SIZE     = 1       # Must be 1 for memory efficiency on 8 GB VRAM
CHECKPOINT_EVERY = 10    # Save periodic checkpoint every N epochs
EARLY_STOP_PATIENCE = 30 # Stop if val loss doesn't improve for N epochs

# Data split (fraction)
VAL_RATIO  = 0.10
TEST_RATIO = 0.10
SEED       = 42

# ============================================================================
# INFERENCE
# ============================================================================
INFERENCE_STRIDE = 32     # Patch overlap stride (smaller = smoother, slower)
INFERENCE_PATCH  = 256    # Must match PATCH_SIZE used during training

# ============================================================================
# MODEL
# ============================================================================
N_OUTPUT_CHANNELS = 2     # Channel 0 = Overtext, Channel 1 = Undertext

# ============================================================================
# LOSS WEIGHTS
# ============================================================================
LOSS_MSE_WEIGHT  = 0.4
LOSS_SSIM_WEIGHT = 0.3
LOSS_EDGE_WEIGHT = 0.2
LOSS_L1_WEIGHT   = 0.1
