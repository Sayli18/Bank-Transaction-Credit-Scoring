import os
import numpy as np
import pandas as pd


def create_monthly_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates transaction-level data into monthly income/expense targets per user.

    Targets created:
      - income          : total incoming amount per user-month
      - expenses        : total outgoing amount per user-month
      - log_income      : log1p(income)  — regression target
      - log_expenses    : log1p(expenses) — regression target
      - net_positive    : 1 if income > expenses, 0 otherwise
                          (creditworthiness label; P(net_positive=1) = confidence score)
      - income_present  : 1 if user had any income that month
      - expense_present : 1 if user had any expense that month

    Users active in a month but with only income or only expenses get 0 for the missing side.

    Returns
    -------
    pd.DataFrame
        Transaction-level DataFrame with target columns merged in.
    """
    # Aggregate incoming flows
    income = (
        df[df["direction"] == "In"]
        .groupby(["user_id", "month"])["amount_n26_currency"]
        .sum()
        .rename("income")
    )

    # Aggregate outgoing flows
    expense = (
        df[df["direction"] == "Out"]
        .groupby(["user_id", "month"])["amount_n26_currency"]
        .sum()
        .rename("expenses")
    )

    # Outer join — keep record even if only income or only expenses exist
    targets = (
        pd.DataFrame(income)
        .join(expense, how="outer")
        .fillna(0)
        .reset_index()
    )

    targets["log_income"]      = np.log1p(targets["income"])
    targets["log_expenses"]    = np.log1p(targets["expenses"])
    targets["net_positive"]    = (targets["income"] > targets["expenses"]).astype(int)
    targets["income_present"]  = (targets["income"] > 0).astype(int)
    targets["expense_present"] = (targets["expenses"] > 0).astype(int)

    print(f"Total user-month observations : {len(targets)}")
    print(f"Average monthly income        : {targets['income'].mean():.2f}")
    print(f"Average monthly expenses      : {targets['expenses'].mean():.2f}")
    print(f"net_positive rate             : {targets['net_positive'].mean():.2%} "
          f"({targets['net_positive'].sum()} net cash flow positive user-months)")

    return df.merge(targets, on=["user_id", "month"], how="left")


def save_processed(df: pd.DataFrame, config: dict) -> None:
    """
    Saves the processed user-month DataFrame to the path specified in config.

    Reads path from: config['data_paths']['processed_data']
    Creates the output directory if it does not exist.
    """
    path = config["data_paths"]["processed_data"]
    directory = os.path.dirname(path)

    if directory and not os.path.exists(directory):
        os.makedirs(directory)

    df.to_csv(path, index=False)
    print(f"Saved processed data to: {path}  (shape={df.shape})")