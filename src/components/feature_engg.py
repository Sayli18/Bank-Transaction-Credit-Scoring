"""
feature_engg.py

Builds the full user-month feature matrix from transaction-level data.

Functions

engineer_user_month_features  : volume, transaction type mix, and MCC spend mix features
engineer_tx_gap_features      : transaction timing gap statistics per user-month
collapse_and_keep_features    : deduplicate to one row per user-month, retain model columns
lagged_features               : lag-1, expanding mean/std, consistency, and ratio features
                                for income and expenses (no leakage via shift(1))
lagged_engineered_features    : lag-1 versions of all volume, mix, and gap features

"""
import numpy as np
import pandas as pd


def engineer_user_month_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Computes user-month behavioural features from transaction-level data.

    Features created:
      Volume   : n_tx, avg_tx_amount, log_avg_tx_amount, n_income_tx, n_expense_tx
      Income mix  : {type}_pct_income  for each income transaction type
      Expense mix : {type}_pct_expense for each expense transaction type
      MCC mix  : essential_pct, non_essential_pct  (card transactions only)

    Config keys used:
      feature_engineering.income_tx_types       list of income transaction type codes
      feature_engineering.expense_tx_types      list of expense transaction type codes
      feature_engineering.essential_mcc_groups  list of MCC group IDs classed as essential
      feature_engineering.non_essential_mcc_groups

    All percentage columns are filled with 0 where NaN (no transactions of that type).

    Returns
    -------
    pd.DataFrame
        Transaction-level DataFrame with new feature columns appended.
    """
    fe_cfg = config["feature_engineering"]
    income_types      = fe_cfg["income_tx_types"] # ["CT", "DR", "BBU"
    expense_types     = fe_cfg["expense_tx_types"] # ["PT", "DT", "DD", "FT", "BUB", "TUB"]
    essential_mcc     = set(fe_cfg["essential_mcc_groups"])
    non_essential_mcc = set(fe_cfg["non_essential_mcc_groups"])

    data = df.copy()

    # ── 1. Volume features ────────────────────────────────────────────────────
    data["n_tx"]             = data.groupby(["user_id", "month"])["user_id"].transform("count")
    data["avg_tx_amount"]    = data.groupby(["user_id", "month"])["amount_novusbank_currency"].transform("mean")
    data["log_avg_tx_amount"] = np.log1p(data["avg_tx_amount"])

    data["median_tx_amount"]     = data.groupby(["user_id", "month"])["amount_novusbank_currency"].transform("median")
    data["max_tx_amount"]        = data.groupby(["user_id", "month"])["amount_novusbank_currency"].transform("max")
    data["std_tx_amount"]        = data.groupby(["user_id", "month"])["amount_novusbank_currency"].transform("std").fillna(0)
    data["log_max_tx_amount"]    = np.log1p(data["max_tx_amount"])
    data["log_median_tx_amount"] = np.log1p(data["median_tx_amount"])
    data["cv_tx_amount"]         = data["std_tx_amount"] / (data["avg_tx_amount"] + 1)

    # Max single income transaction (captures salary deposits)
    data["max_income_tx_amount"] = (
        data[data["direction"] == "In"]
        .groupby(["user_id", "month"])["amount_novusbank_currency"].transform("max")
    )
    data["max_income_tx_amount"] = data.groupby(["user_id", "month"])["max_income_tx_amount"].transform("max").fillna(0)
    data["log_max_income_tx_amount"] = np.log1p(data["max_income_tx_amount"])

    # ── 2. Directional counts ─────────────────────────────────────────────────
    # Compute on matching rows only, then broadcast max back to all group rows
    data["n_income_tx"] = (
        data[data["direction"] == "In"]
        .groupby(["user_id", "month"])["user_id"].transform("count")
    )
    data["n_expense_tx"] = (
        data[data["direction"] == "Out"]
        .groupby(["user_id", "month"])["user_id"].transform("count")
    )
    data["n_income_tx"]  = data.groupby(["user_id", "month"])["n_income_tx"].transform("max").fillna(0)
    data["n_expense_tx"] = data.groupby(["user_id", "month"])["n_expense_tx"].transform("max").fillna(0)

    # ── 3. Income type mix ────────────────────────────────────────────────────
    income_df    = data[data["direction"] == "In"]
    income_total = income_df.groupby(["user_id", "month"])["amount_novusbank_currency"].sum()

    for tx_type in income_types:
        amt = (
            income_df[income_df["transaction_type"] == tx_type]
            .groupby(["user_id", "month"])["amount_novusbank_currency"].sum()
        )
        pct = (amt / income_total).rename(f"{tx_type.lower()}_pct_income") # share spent by user for differnt income type trx in the month
        data = data.merge(pct.reset_index(), on=["user_id", "month"], how="left") 

    # ── 4. Expense type mix ───────────────────────────────────────────────────
    expense_df    = data[data["direction"] == "Out"]
    expense_total = expense_df.groupby(["user_id", "month"])["amount_novusbank_currency"].sum()

    for tx_type in expense_types:
        amt = (
            expense_df[expense_df["transaction_type"] == tx_type]
            .groupby(["user_id", "month"])["amount_novusbank_currency"].sum()
        )
        pct = (amt / expense_total).rename(f"{tx_type.lower()}_pct_expense") # share spent by user for differnt expense type trx in the month
        data = data.merge(pct.reset_index(), on=["user_id", "month"], how="left") 

    # ── 5. MCC spending mix (card transactions only) ──────────────────────────
    card_tx    = data[data["agent"] == "Card"].copy()
    card_total = card_tx.groupby(["user_id", "month"])["amount_novusbank_currency"].sum()

    for label, mcc_set in [("essential_pct", essential_mcc), ("non_essential_pct", non_essential_mcc)]:
        amt = (
            card_tx[card_tx["mcc_group"].isin(mcc_set)]
            .groupby(["user_id", "month"])["amount_novusbank_currency"].sum()
        )
        pct = (amt / card_total).rename(label) # share spent by user for essential and non essential expenses
        data = data.merge(pct.reset_index(), on=["user_id", "month"], how="left")

    pct_cols = [c for c in data.columns if "_pct" in c]
    data[pct_cols] = data[pct_cols].fillna(0)

    print(f"User-month features added — shape: {data.shape}")
    return data


def engineer_tx_gap_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes transaction gap statistics per user-month.

    Features created:
      avg_days_between_tx : typical rhythm (NaN if n_tx == 1)
      std_days_between_tx : timing consistency (0 if n_tx == 1)
      min_days_between_tx : shortest gap; 0 for same-day bursts (NaN if n_tx == 1)
      max_days_between_tx : longest quiet stretch in the month (NaN if n_tx == 1)

    Gaps are computed within each user-month — month boundaries are never crossed.
    NaN gap features are left as NaN for LightGBM/XGBoost native handling.

    Returns
    -------
    pd.DataFrame
        Transaction-level DataFrame with gap feature columns appended.
    """
    data = df.copy()
    data["transaction_date"] = pd.to_datetime(data["transaction_date"])
    data = data.sort_values(["user_id", "month", "transaction_date"]).reset_index(drop=True)

    data["_gap"] = (
        data.groupby(["user_id", "month"])["transaction_date"]
        .diff().dt.days
    )

    gap_stats = (
        data.groupby(["user_id", "month"])["_gap"]
        .agg(
            avg_days_between_tx="mean",
            std_days_between_tx="std",
            min_days_between_tx="min",
            max_days_between_tx="max",
        )
        .reset_index()
    )

    data = data.drop(columns=["_gap"])

    # Drop stale versions to avoid duplicate columns on re-run
    existing = [c for c in gap_stats.columns if c in data.columns and c not in ("user_id", "month")]
    if existing:
        data = data.drop(columns=existing)

    data = data.merge(gap_stats, on=["user_id", "month"], how="left")
    data["std_days_between_tx"] = data["std_days_between_tx"].fillna(0)

    print(f"Transaction gap features added — shape: {data.shape}")
    return data


def collapse_and_keep_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Deduplicates to one row per user-month and retains only the modelling columns.

    Column list is read from config['feature_engineering']['cols_to_keep'].
    Any column listed in config but absent from df is skipped with a warning.

    Returns
    -------
    pd.DataFrame
        User-month level DataFrame ready for lag feature engineering.
    """
    cols_to_keep = config["feature_engineering"]["cols_to_keep"]

    existing = [c for c in cols_to_keep if c in df.columns]
    missing  = [c for c in cols_to_keep if c not in df.columns]
    if missing:
        print(f"Warning: columns not found in DataFrame (skipped): {missing}")

    df_final = (
        df.drop_duplicates(subset=["user_id", "month"])[existing]
        .sort_values(["user_id", "month"])
        .reset_index(drop=True)
    )

    print(f"Collapsed to user-month level — shape: {df_final.shape}")
    return df_final


def lagged_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates lag-1 versions of all current-month engineered features
    (volume, transaction type mix, MCC spend mix, gap stats).

    These features are computed from a month's transactions and stored in the
    processed CSV. They cannot be used directly for prediction because they
    require that month's data to be complete. Lagging by 1 month makes them
    available at prediction time without any same-month leakage.

    Only lag-1 is used (not lag-2) to avoid excessive sparsity on the
    6-month panel — users with only 1 month of history will have lag-1
    populated, whereas lag-2 would be NaN for the majority of the panel.

    NaNs (first month of a user's history) are left as NaN.
    Tree models handle missing values natively.

    Returns
    -------
    pd.DataFrame
        User-month level DataFrame with all lagged engineered columns appended.
    """
    data = df.sort_values(["user_id", "month"]).reset_index(drop=True).copy()
    grp  = data.groupby("user_id")

    engineered_cols = [
        # Volume (log scale for amount features)
        "n_tx", "log_avg_tx_amount", "n_income_tx", "n_expense_tx",
        "log_max_tx_amount", "log_median_tx_amount", "cv_tx_amount",
        "log_max_income_tx_amount",
        # Income type mix
        "ct_pct_income", "dr_pct_income", "bbu_pct_income",
        # Expense type mix
        "pt_pct_expense", "dt_pct_expense", "dd_pct_expense",
        "ft_pct_expense", "bub_pct_expense", "tub_pct_expense",
        # MCC spending mix
        "essential_pct", "non_essential_pct",
        # Transaction gap features
        "avg_days_between_tx", "std_days_between_tx",
        "min_days_between_tx", "max_days_between_tx",
    ]

    new_lag_cols = []
    for col in engineered_cols:
        if col not in data.columns:
            continue
        lag_col = f"{col}_lag1"
        data[lag_col] = grp[col].shift(1)
        new_lag_cols.append(lag_col)

    print(f"Lagged engineered features added ({len(new_lag_cols)} cols) — shape: {data.shape}")
    return data


def lagged_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds lag-1, expanding, consistency, and ratio features for income and expenses.

    All features use shift(1) before any aggregation so only prior months
    are used — no leakage into the current month being predicted.

    Features created:
      Lags        : income_lag1, expenses_lag1
      Expanding   : avg_income_so_far, avg_expense_so_far,
                    std_income_so_far, std_expense_so_far
                    (ddof=0 so single-observation std = 0 not NaN)
      Cash flow   : net_cashflow_positive_lag1  (1.0 if income_lag1 > expenses_lag1,
                    NaN if either lag is missing)
      Presence    : income_present_lag1, expense_present_lag1
      Consistency : n_income_months_so_far, n_expense_months_so_far
      Ratio       : expense_ratio  (expenses_lag1 / (avg_expense_so_far + 1))

    NaNs (first month — no prior history) are left as NaN.
    Tree models handle missing values natively.

    Returns
    -------
    pd.DataFrame
        User-month level DataFrame with lag feature columns appended.
    """
    data = df.sort_values(["user_id", "month"]).reset_index(drop=True).copy()
    grp  = data.groupby("user_id")

    # ── Lag-1 values ──────────────────────────────────────────────────────────
    data["income_lag1"]   = grp["income"].shift(1)
    data["expenses_lag1"] = grp["expenses"].shift(1)

    # ── Expanding mean / std (ddof=0 so single-observation std = 0, not NaN) ──
    data["avg_income_so_far"]  = grp["income"].transform(lambda x: x.shift(1).expanding().mean())
    data["avg_expense_so_far"] = grp["expenses"].transform(lambda x: x.shift(1).expanding().mean())
    data["std_income_so_far"]  = grp["income"].transform(lambda x: x.shift(1).expanding().std(ddof=0))
    data["std_expense_so_far"] = grp["expenses"].transform(lambda x: x.shift(1).expanding().std(ddof=0))

    # ── Log1p of lag-1 and expanding means (NaN propagates naturally) ─────────
    data["log_income_lag1"]        = np.log1p(data["income_lag1"])
    data["log_expenses_lag1"]      = np.log1p(data["expenses_lag1"])
    data["log_avg_income_so_far"]  = np.log1p(data["avg_income_so_far"])
    data["log_avg_expense_so_far"] = np.log1p(data["avg_expense_so_far"])

    # ── Cash flow flag (NaN when lag is missing) ──────────────────────────────
    both_known = data["income_lag1"].notna() & data["expenses_lag1"].notna()
    data["net_cashflow_positive_lag1"] = np.where(
        both_known,
        (data["income_lag1"] > data["expenses_lag1"]).astype(float),
        np.nan,
    )

    # ── Presence lag — was there any income / expense last month? ─────────────
    data["income_present_lag1"]  = grp["income_present"].shift(1)
    data["expense_present_lag1"] = grp["expense_present"].shift(1)

    # ── Consistency — how many prior months had income / expenses > 0? ────────
    data["n_income_months_so_far"]  = grp["income_present"].transform(
        lambda x: x.shift(1).expanding().sum()
    )
    data["n_expense_months_so_far"] = grp["expense_present"].transform(
        lambda x: x.shift(1).expanding().sum()
    )

    # ── Ratio — is last month above or below the user's own average? ──────────
    data["expense_ratio"] = data["expenses_lag1"] / (data["avg_expense_so_far"] + 1)

    print(f"Lagged features added — shape: {data.shape}")
    return data
