"""
ChronoScribe V3 — Pipeline Orchestrator
=========================================
One-command runner for the entire workflow:
    python run_pipeline.py                 # Full: targets → train → infer
    python run_pipeline.py --step targets  # Only generate targets
    python run_pipeline.py --step train    # Only train
    python run_pipeline.py --step infer    # Only run inference
    python run_pipeline.py --step eval     # Only evaluate

Author: ChronoScribe Project
Version: 3.0.0
"""

import sys
import argparse
import time


def _run_step(name: str, module_name: str, step_args: list[str] | None = None):
    """Import and run a step module's main() function."""
    print(f"\n{'='*70}")
    print(f"  STEP: {name}")
    print(f"{'='*70}\n")

    t0 = time.time()

    # Inject args if needed
    if step_args:
        old_argv = sys.argv
        sys.argv = [module_name + ".py"] + step_args

    try:
        if module_name == "targets":
            from targets import main
            main()
        elif module_name == "train":
            from train import parse_args, train
            train(parse_args())
        elif module_name == "inference":
            from inference import main
            main()
        elif module_name == "evaluate":
            from evaluate import main
            main()
        else:
            print(f"Unknown step: {module_name}")
            return
    finally:
        if step_args:
            sys.argv = old_argv

    elapsed = time.time() - t0
    print(f"\n  ✓ {name} completed in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(
        description="ChronoScribe V3 — Pipeline Orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Steps:
  targets   Generate PCA, Quotient, MNF, RX targets for all folios
  train     Train the Residual Attention U-Net
  infer     Run inference on all folios
  eval      Evaluate model on test set

Examples:
  python run_pipeline.py                    # Full pipeline
  python run_pipeline.py --step targets     # Only targets
  python run_pipeline.py --step train --resume  # Resume training
        """,
    )
    parser.add_argument(
        "--step",
        choices=["targets", "train", "infer", "eval"],
        default=None,
        help="Run only this step (default: run all)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume training (only for train step)")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--no-mnf", action="store_true", help="Skip MNF in target generation")
    parser.add_argument("--folio", default=None, help="Process single folio only")

    args = parser.parse_args()

    print("=" * 70)
    print("  CHRONOSCRIBE V3 — PIPELINE ORCHESTRATOR")
    print("=" * 70)

    total_t0 = time.time()

    steps = []
    if args.step:
        steps = [args.step]
    else:
        steps = ["targets", "train", "infer", "eval"]

    for step in steps:
        step_args = []

        if step == "targets":
            if args.no_mnf:
                step_args.append("--no-mnf")
            if args.folio:
                step_args.extend(["--folio", args.folio])
            _run_step("Target Generation", "targets", step_args or None)

        elif step == "train":
            if args.resume:
                step_args.append("--resume")
            if args.epochs:
                step_args.extend(["--epochs", str(args.epochs)])
            _run_step("Model Training", "train", step_args or None)

        elif step == "infer":
            if args.folio:
                step_args.extend(["--folio", args.folio])
            _run_step("Batch Inference", "inference", step_args or None)

        elif step == "eval":
            _run_step("Evaluation", "evaluate", step_args or None)

    total_elapsed = time.time() - total_t0
    print(f"\n{'='*70}")
    print(f"  PIPELINE COMPLETE — Total time: {total_elapsed/60:.1f} minutes")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
