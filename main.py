import argparse
import yaml

from src.pipelines.data_pipeline import run_data_pipeline
from src.pipelines.training_pipeline import run_training_pipeline
from src.pipelines.inference_pipeline import run_inference_pipeline


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run_full_pipeline(config: dict,
                      aug_csv_path: str = None,
                      evaluate_august: bool = False):
    """
    Runs the complete end-to-end pipeline:

      1. Data pipeline    — raw CSVs → processed user-month feature matrix
      2. Training pipeline — feature matrix → trained models + evaluation plots
      3. Inference pipeline (optional) — August CSV → predictions (+ metrics)

    Parameters
    ----------
    config : dict
        Loaded config.yaml dictionary.
    aug_csv_path : str, optional
        Path to August transaction CSV. If provided, inference is run after
        training. If None, only data + training pipelines are executed.
    evaluate_august : bool
        If True, compute and print evaluation metrics for August predictions.
        Requires that ground-truth income/expenses are recoverable from the
        August CSV (i.e. the direction column is present).
    """
    print("=" * 60)
    print("  N26 Credit Worthiness — Full Pipeline")
    print("=" * 60)

    # ── Stage 1: Data ─────────────────────────────────────────────────────────
    print("\n[STAGE 1] DATA PIPELINE")
    print("-" * 60)
    run_data_pipeline(config, save=True)

    # ── Stage 2: Training ─────────────────────────────────────────────────────
    print("\n[STAGE 2] TRAINING PIPELINE")
    print("-" * 60)
    results, df = run_training_pipeline(config)

    # ── Stage 3: Inference (optional) ────────────────────────────────────────
    if aug_csv_path:
        print("\n[STAGE 3] INFERENCE PIPELINE")
        print("-" * 60)
        predictions, metrics = run_inference_pipeline(
            config=config,
            results=results,
            aug_csv_path=aug_csv_path,
            history_df=df,
            evaluate=evaluate_august,
        )
        return results, predictions, metrics

    return results, None, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="N26 Credit Worthiness Pipeline")
    parser.add_argument(
        "--config", default="config/config.yaml",
        help="Path to config YAML (default: config/config.yaml)"
    )
    parser.add_argument(
        "--aug-csv", default=None,
        help="Path to August transaction CSV for inference (optional)"
    )
    parser.add_argument(
        "--evaluate", action="store_true",
        help="Evaluate August predictions against ground truth"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    run_full_pipeline(
        config=config,
        aug_csv_path=args.aug_csv,
        evaluate_august=args.evaluate,
    )