"""
training_pipeline.py

Orchestrates the full model training workflow — from the processed feature
matrix through evaluation and final model persistence.

Run directly:
    uv run src/pipelines/training_pipeline.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.components.data_loader import load_processed_data
from src.components.train import train_all_models, save_best_models
from src.components.evaluation import print_summary, plot_evaluation


def run_training_pipeline(config: dict):
    """
    Loads the processed feature matrix then trains, evaluates and plots all models.

    Expects the data pipeline to have already been run so that
    config['data_paths']['processed_data'] exists on disk.

    Steps
    -----
    1. Load processed user-month feature matrix from disk
    2. Train all models — runs Optuna tuning first if tuning.enabled=true,
    then expanding window CV + holdout for LightGBM and XGBoost across
    all targets (log_income, log_expenses, net_positive)
    3. Print CV-average and holdout metric summary tables
    4. Save best model per target: selects the winning algorithm (LightGBM or
    XGBoost) based on holdout metrics, retrains it on all months (3–7),
    and saves to models/ as joblib — this is the model used for inference
    5. Save evaluation plots to output/

    Parameters
    ----------
    config : dict
        Loaded config.yaml dictionary.

    Returns
    -------
    results : dict
        Output of train_all_models(). Keys: 'income', 'expenses', 'net_positive'.
    df : pd.DataFrame
        The user-month feature matrix used for training.
    """
    # ── Step 1: Load ──────────────────────────────────────────────────────────
    print("── Step 1: Load processed data ─────────────────────────────────")
    df = load_processed_data(config)

    # ── Step 2: Train ─────────────────────────────────────────────────────────
    print("\n── Step 2: Train models ────────────────────────────────────────")
    if config.get("tuning", {}).get("enabled", False):
        print("   tuning.enabled=true — Optuna search will run before training")
    results = train_all_models(df, config)

    # ── Step 3: Summary ───────────────────────────────────────────────────────
    print("\n── Step 3: Evaluation summary ──────────────────────────────────")
    print_summary(results)

    # ── Step 4: Save best models ──────────────────────────────────────────────
    print("\n── Step 4: Save best models ────────────────────────────────────")
    save_best_models(results, df, config)

    # ── Step 5: Plots ─────────────────────────────────────────────────────────
    print("\n── Step 5: Evaluation plots ────────────────────────────────────")
    plot_evaluation(results, config)

    print("\nTraining pipeline complete.")
    return results, df


if __name__ == "__main__":
    import yaml
    import argparse

    parser = argparse.ArgumentParser(description="Run the training pipeline.")
    parser.add_argument("--config", default="config/config.yaml",
                        help="Path to config YAML")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    run_training_pipeline(config)