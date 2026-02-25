"""
data_pipeline.py

Orchestrates the full data preparation pipeline from raw CSVs to a
modelling-ready user-month feature matrix saved to disk.

Run directly:
    uv run src/pipelines/data_pipeline.py
    uv run src/pipelines/data_pipeline.py --no-save   #(skips writing the CSV to disk)

"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.components.data_loader import load_and_merge_data, preprocess_df
from src.components.preprocessing import create_monthly_targets, save_processed
from src.components.feature_engg import (
    engineer_user_month_features,
    engineer_tx_gap_features,
    collapse_and_keep_features,
    lagged_features,
    lagged_engineered_features,
)


def run_data_pipeline(config: dict, save: bool = True):
    """
    Runs the full data preparation pipeline from raw CSVs to a
    modelling-ready user-month feature matrix.

    Steps
    -----
    1. Load raw transactions and merge transaction-type metadata
    2. Preprocess (parse dates, fill MCC sentinel, factorise types)
    3. Create monthly targets  (income, expenses, log targets, net_positive)
    4. Engineer user-month features (volume, type mix, MCC mix)
    5. Engineer transaction gap features (avg/std/min/max days between tx)
    6. Collapse to user-month level (one row per user-month; keeps raw engineered
       features for lagging — they are NOT used directly as model inputs)
    7. Add income/expense lag & expanding features (lag-1/2, avg/std so far)
    8. Add lagged engineered features (lag-1/2 of volume, type mix, MCC, gap stats)
    9. Optionally save the processed DataFrame to config data_paths.processed_data

    Parameters
    ----------
    config : dict
        Loaded config.yaml dictionary.
    save : bool
        If True, saves the final DataFrame to the processed data path.

    Returns
    -------
    pd.DataFrame
        User-month level feature matrix with targets and lag features.
    """
    print("── Step 1: Load & merge raw data ───────────────────────────────")
    df = load_and_merge_data(config)
    print(f"   Loaded {len(df):,} transactions for {df['user_id'].nunique():,} users")

    print("── Step 2: Preprocess ──────────────────────────────────────────")
    df = preprocess_df(df, config)

    print("── Step 3: Create monthly targets ──────────────────────────────")
    df = create_monthly_targets(df)

    print("── Step 4: Engineer user-month features ────────────────────────")
    df = engineer_user_month_features(df, config)

    print("── Step 5: Engineer transaction gap features ───────────────────")
    df = engineer_tx_gap_features(df)

    print("── Step 6: Collapse to user-month level ────────────────────────")
    df = collapse_and_keep_features(df, config)

    print("── Step 7: Add income/expense lag & expanding features ──────────")
    df = lagged_features(df)

    print("── Step 8: Add lagged engineered features ───────────────────────")
    df = lagged_engineered_features(df)

    if save:
        print("── Step 9: Save processed data ──────────────────────────────────")
        save_processed(df, config)

    print(f"\nData pipeline complete — final shape: {df.shape}")
    return df


if __name__ == "__main__":
    import yaml

    parser_description = "Run the data preparation pipeline."
    import argparse
    parser = argparse.ArgumentParser(description=parser_description)
    parser.add_argument("--config", default="config/config.yaml",
                        help="Path to config YAML")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip saving the processed DataFrame to disk")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    run_data_pipeline(config, save=not args.no_save)