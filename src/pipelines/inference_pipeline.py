"""
inference_pipeline.py

Orchestrates inference on the August holdout set using trained models.


Run directly:
    uv run src/pipelines/inference_pipeline.py
    uv run src/pipelines/inference_pipeline.py --no-evaluate #skips computing metrics and saving plots, in prod when ground thruth not avaiable  
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.components.predict import (
    build_test_features,
    load_models,
    predict,
    compute_august_metrics,
    plot_august_evaluation,
)


def run_inference_pipeline(config: dict, evaluate: bool = True):
    """
    Runs the full inference pipeline on raw August transaction data.

    Steps
    -----
    1. Build August feature matrix from combined raw training + August data
       (full pipeline: preprocess → targets → feature engineering → lag features)
       Saves processed features to config['data_paths']['processed_hold']
    2. Load trained models from config['evaluation']['model_dir']
    3. Predict income, expenses, net_positive for each August user
    4. Optionally evaluate predictions against ground-truth targets

    Parameters
    ----------
    config : dict
        Loaded config.yaml dictionary.
    evaluate : bool
        If True, compute and print metrics against ground-truth targets.

    Returns
    -------
    predictions : pd.DataFrame
        One row per user with columns:
          user_id, pred_log_income, pred_income,
          pred_log_expenses, pred_expenses,
          pred_net_positive_prob, pred_net_positive
    metrics : dict or None
        Evaluation metrics dict (only when evaluate=True).
    """
    # ── Step 1: Build August features ────────────────────────────────────────
    print("── Step 1: Build August feature matrix ─────────────────────────")
    aug_features = build_test_features(config)

    # ── Step 2: Load models ───────────────────────────────────────────────────
    print("\n── Step 2: Load trained models ─────────────────────────────────")
    models = load_models(config)

    # ── Step 3: Predict ───────────────────────────────────────────────────────
    print("\n── Step 3: Predict ─────────────────────────────────────────────")
    predictions = predict(aug_features, models, config)
    print(f"   Predictions generated for {len(predictions):,} users")
    print(predictions[["user_id", "pred_income", "pred_expenses",
                        "pred_net_positive_prob", "pred_net_positive"]].head())

    # ── Step 4: Evaluate (optional) ───────────────────────────────────────────
    metrics = None
    if evaluate:
        print("\n── Step 4: Evaluate against ground truth ───────────────────────")
        metrics = compute_august_metrics(aug_features, predictions)

        print("\n── Step 5: Evaluation plots ────────────────────────────────────")
        plot_august_evaluation(aug_features, predictions, config)

    print("\nInference pipeline complete.")
    return predictions, metrics


if __name__ == "__main__":
    import yaml
    import argparse

    parser = argparse.ArgumentParser(description="Run the inference pipeline.")
    parser.add_argument("--config", default="config/config.yaml",
                        help="Path to config YAML")
    parser.add_argument("--no-evaluate", action="store_true",
                        help="Skip evaluation against ground truth")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    run_inference_pipeline(config, evaluate=not args.no_evaluate)