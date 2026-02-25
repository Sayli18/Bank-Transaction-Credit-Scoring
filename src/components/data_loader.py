"""                                                                                                                                                                        
Handles loading and basic preprocessing of raw transaction data, loading of test and processed data.

load_and_merge_data  : load training CSV and merge transaction-type metadata
preprocess_df        : parse dates, extract month, fill MCC sentinel, sort
load_test_data       : load + merge + preprocess test CSV in one call
load_processed_data  : load already-processed feature matrix from disk

"""

import pandas as pd


def load_and_merge_data(config: dict) -> pd.DataFrame:
    """
    Loads raw transaction CSV and merges transaction type metadata.

    Reads:
      - raw_data      : main transaction file
      - raw_data_trxtyp : transaction type lookup (direction, agent)

    Returns
    -------
    pd.DataFrame
        Merged transaction-level DataFrame.
    """
    df = pd.read_csv(config["data_paths"]["raw_data"])
    tx = pd.read_csv(config["data_paths"]["raw_data_trxtyp"])

    df = df.merge(
        tx[["type", "direction", "agent"]],
        left_on="transaction_type",
        right_on="type",
        how="left",
    )

    return df


def preprocess_df(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Applies data-type transformations to the raw transaction DataFrame.

    Transformations:
      - Parse transaction_date to datetime
      - Extract month and day_of_week
      - Fill missing mcc_group with sentinel value (config: preprocessing.mcc_missing_fill -1)
      - Cast agent to category
      - Sort by user_id, transaction_date

    Returns
    -------
    pd.DataFrame
        Preprocessed transaction-level DataFrame.
    """
    mcc_fill = config["preprocessing"]["mcc_missing_fill"]
    df["mcc_group"] = df["mcc_group"].fillna(mcc_fill)

    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    df["month"]    = df["transaction_date"].dt.month
    df["day_week"] = df["transaction_date"].dt.dayofweek
    df["agent"] = df["agent"].astype("category")

    df = df.sort_values(["user_id", "transaction_date"]).reset_index(drop=True)

    return df


def load_test_data(config: dict) -> pd.DataFrame:
    """
    Loads, merges and preprocesses the test transaction CSV for inference.

    Mirrors load_and_merge_data + preprocess_df in a single call.
    Reads path from config['data_paths']['test_data'].

    Returns
    -------
    pd.DataFrame
        Preprocessed transaction-level DataFrame ready for feature engineering.
    """
    csv_path = config["data_paths"]["test_data"]
    df = pd.read_csv(csv_path)
    tx = pd.read_csv(config["data_paths"]["raw_data_trxtyp"])

    df = df.merge(
        tx[["type", "direction", "agent"]],
        left_on="transaction_type",
        right_on="type",
        how="left",
    )

    df = preprocess_df(df, config)
    print(f"Loaded {len(df):,} transactions, "
          f"{df['user_id'].nunique():,} users from {csv_path}")
    return df


def load_processed_data(config: dict) -> pd.DataFrame:
    """
    Loads the processed user-month feature matrix from disk.

    Reads path from: config['data_paths']['processed_data']
    Use this in the training and inference pipelines instead of
    re-running the data pipeline each time.

    Returns
    -------
    pd.DataFrame
        User-month level feature matrix with targets and lag features.
    """
    path = config["data_paths"]["processed_data"]
    df   = pd.read_csv(path)
    print(f"Loaded processed data from {path}  (shape={df.shape})")
    return df