"""
main.py

Entry point for the full end-to-end NovusBank credit worthiness pipeline.

Runs all three stages in sequence:
  1. Data pipeline    — raw CSVs → processed user-month feature matrix
  2. Training pipeline — feature matrix → CV evaluation + final models saved to disk
  3. Inference pipeline — August transactions → predictions + evaluation plots

The August CSV path is read from config['data_paths']['test_data'].
Set --no-evaluate to skip metrics and plots for the inference stage.

Run directly:
    uv run main.py
    uv run main.py --no-evaluate
    uv run main.py --config config/config.yaml
"""
import argparse
import yaml

from src.pipelines.data_pipeline import run_data_pipeline
from src.pipelines.training_pipeline import run_training_pipeline
from src.pipelines.inference_pipeline import run_inference_pipeline


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run_full_pipeline(config: dict, evaluate_august: bool = True):
    """
    Runs the complete end-to-end pipeline:

      1. Data pipeline     — raw CSVs → processed user-month feature matrix
      2. Training pipeline — feature matrix → trained models + evaluation plots
      3. Inference pipeline — August CSV → predictions (+ metrics and plots)

    Parameters
    ----------
    config : dict
        Loaded config.yaml dictionary.
    evaluate_august : bool
        If True, compute metrics and save evaluation plots for August predictions.
    """
    print("=" * 60)
    print("  NovusBank Credit Worthiness — Full Pipeline")
    print("=" * 60)

    # ── Stage 1: Data ─────────────────────────────────────────────────────────
    print("\n[STAGE 1] DATA PIPELINE")
    print("-" * 60)
    run_data_pipeline(config, save=True)

    # ── Stage 2: Training ─────────────────────────────────────────────────────
    print("\n[STAGE 2] TRAINING PIPELINE")
    print("-" * 60)
    run_training_pipeline(config)

    # ── Stage 3: Inference ────────────────────────────────────────────────────
    print("\n[STAGE 3] INFERENCE PIPELINE")
    print("-" * 60)
    predictions, metrics = run_inference_pipeline(config, evaluate=evaluate_august)

    return predictions, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NovusBank Credit Worthiness Pipeline")
    parser.add_argument(
        "--config", default="config/config.yaml",
        help="Path to config YAML (default: config/config.yaml)"
    )
    parser.add_argument(
        "--no-evaluate", action="store_true",
        help="Skip evaluation of August predictions against ground truth"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    run_full_pipeline(config, evaluate_august=not args.no_evaluate)