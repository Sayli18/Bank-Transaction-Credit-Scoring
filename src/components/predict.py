"""
predict.py

Builds August features, loads trained models, generates predictions,
evaluates against ground-truth targets, and produces evaluation plots
for the August holdout set.

Functions

build_test_features      : combines raw training + August transactions, runs full
                           feature pipeline, filters to August, saves to disk
save_test_features       : saves the August feature matrix to CSV
load_models              : loads the three best joblib models from disk
predict                  : generates income, expense, and net_positive predictions
                           for August using only lag features (to ensure no leakage)
compute_august_metrics   : evaluates predictions against August ground-truth targets
plot_august_income       : predicted vs actual and residual plot for August income
plot_august_expenses     : predicted vs actual and residual plot for August expenses
plot_august_net_positive : ROC curve, PR curve, and threshold analysis for August
plot_august_evaluation   : runs all three August evaluation plots in sequence

"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve

from src.components.data_loader import load_and_merge_data, preprocess_df
from src.components.preprocessing import create_monthly_targets
from src.components.feature_engg import (
    engineer_user_month_features,
    engineer_tx_gap_features,
    collapse_and_keep_features,
    lagged_features,
    lagged_engineered_features,
)
from src.components.evaluation import regression_metrics, classification_metrics


# ── Feature builder ───────────────────────────────────────────────────────────

def build_test_features(config: dict) -> pd.DataFrame:
    """
    Builds the August feature matrix by running the full data pipeline
    on the combined raw training + August transaction data.

    Steps
    -----
    1. Load raw training transactions (Feb–Jul) via load_and_merge_data
    2. Load raw August transactions and merge transaction-type metadata
    3. Concatenate at transaction level (Feb–Aug)
    4. Run full feature engineering pipeline on the combined dataset —
       lagged features for August are filled from July naturally via shift(1)
    5. Filter to August rows only
    6. Save to config['data_paths']['processed_hold']

    Parameters
    ----------
    config : dict
        Loaded config.yaml dictionary.

    Returns
    -------
    pd.DataFrame
        User-month level feature matrix for August (one row per user).
    """
    # ── 1. Load raw training data ─────────────────────────────────────────────
    print("   Loading raw training transactions (Feb–Jul)…")
    train_raw = load_and_merge_data(config)
    print(f"   Training: {len(train_raw):,} transactions, "
          f"{train_raw['user_id'].nunique():,} users")

    # ── 2. Load raw August data ───────────────────────────────────────────────
    aug_csv = config["data_paths"]["test_data"]
    tx      = pd.read_csv(config["data_paths"]["raw_data_trxtyp"])
    aug_raw = pd.read_csv(aug_csv).merge(
        tx[["type", "direction", "agent"]],
        left_on="transaction_type", right_on="type", how="left",
    )
    print(f"   August:   {len(aug_raw):,} transactions, "
          f"{aug_raw['user_id'].nunique():,} users  ({aug_csv})")

    # ── 3. Concatenate (Feb–Aug) ────────────────────────────────────────────── 
    combined = pd.concat([train_raw, aug_raw], ignore_index=True) # this is done to create lagged features for august
    print(f"   Combined: {len(combined):,} transactions, "
          f"{combined['user_id'].nunique():,} users")

    # ── 4. Full feature engineering pipeline ─────────────────────────────────
    combined = preprocess_df(combined, config)
    combined = create_monthly_targets(combined)
    combined = engineer_user_month_features(combined, config)
    combined = engineer_tx_gap_features(combined)
    combined = collapse_and_keep_features(combined, config)
    combined = lagged_features(combined)
    combined = lagged_engineered_features(combined)

    # ── 5. Filter to August ───────────────────────────────────────────────────
    aug_month    = combined["month"].max()
    aug_features = combined[combined["month"] == aug_month].reset_index(drop=True)
    print(f"   August feature matrix: {aug_features.shape}  (month={aug_month})")

    # ── 6. Save ───────────────────────────────────────────────────────────────
    save_test_features(aug_features, config)

    return aug_features


# ── Feature saver ─────────────────────────────────────────────────────────────

def save_test_features(aug_features: pd.DataFrame, config: dict) -> None:
    """
    Saves the August feature matrix to config['data_paths']['processed_hold'].
    Default path: data/processed/test_with_features.csv
    """
    hold_path = config["data_paths"].get("processed_hold",
                                         "data/processed/test_with_features.csv")
    os.makedirs(os.path.dirname(hold_path), exist_ok=True)
    aug_features.to_csv(hold_path, index=False)
    print(f"   Saved test features → {hold_path}")


# ── Model loader ──────────────────────────────────────────────────────────────

def load_models(config: dict) -> dict:
    """
    Loads the best trained models (trained on feb-july) from the models directory.

    Expects:
      {model_dir}/best_income_model.joblib 
      {model_dir}/best_expenses_model.joblib
      {model_dir}/best_net_positive_model.joblib

    Returns
    -------
    dict
        Keys: 'income', 'expenses', 'net_positive' — each a fitted model.
    """
    model_dir = config.get("evaluation", {}).get("model_dir", "models")
    models = {
        "income":       joblib.load(os.path.join(model_dir, "best_income_model.joblib")),
        "expenses":     joblib.load(os.path.join(model_dir, "best_expenses_model.joblib")),
        "net_positive": joblib.load(os.path.join(model_dir, "best_net_positive_model.joblib")),
    }
    print(f"   Loaded models from {model_dir}/")
    return models


# ── Predictor ─────────────────────────────────────────────────────────────────

def predict(aug_features: pd.DataFrame, models: dict, config: dict) -> pd.DataFrame:
    """
    Generates predictions for August users using the loaded models.

    Only tree_features columns are used as inputs — income and expenses
    from the current month are NOT used (no leakage).

    Parameters
    ----------
    aug_features : pd.DataFrame
        Output of build_test_features() — one row per user.
    models : dict
        Output of load_models(). Keys: 'income', 'expenses', 'net_positive'.
    config : dict
        Loaded config.yaml dictionary.

    Returns
    -------
    pd.DataFrame
        One row per user with columns:
          user_id,
          pred_log_income, pred_income,
          pred_log_expenses, pred_expenses,
          pred_net_positive_prob, pred_net_positive
    """
    feats = [list(f.keys())[0] for f in config["training"]["tree_features"]]
    X     = aug_features[feats]
    out   = aug_features[["user_id"]].copy()

    # ── Income ────────────────────────────────────────────────────────────────
    log_inc              = np.clip(models["income"].predict(X), 0, None)
    out["pred_log_income"] = log_inc
    out["pred_income"]     = np.expm1(log_inc).round(2)

    # ── Expenses ──────────────────────────────────────────────────────────────
    log_exp                  = np.clip(models["expenses"].predict(X), 0, None)
    out["pred_log_expenses"] = log_exp
    out["pred_expenses"]     = np.expm1(log_exp).round(2)

    # ── net_positive ──────────────────────────────────────────────────────────
    prob                          = models["net_positive"].predict_proba(X)[:, 1]
    out["pred_net_positive_prob"] = prob.round(4)
    out["pred_net_positive"]      = (prob >= 0.5).astype(int)

    return out


# ── Evaluator ─────────────────────────────────────────────────────────────────

def compute_august_metrics(aug_features: pd.DataFrame,
                            predictions: pd.DataFrame) -> dict:
    """
    Evaluates predictions against ground-truth targets in aug_features.

    Uses log-scale predictions stored in predictions (pred_log_income,
    pred_log_expenses) for regression metrics so back-transformation is
    consistent with training evaluation.

    Requires aug_features to contain: log_income, log_expenses, net_positive.

    Parameters
    ----------
    aug_features : pd.DataFrame
        Output of build_test_features() — contains ground-truth columns.
    predictions : pd.DataFrame
        Output of predict() — contains pred_log_income, pred_log_expenses,
        pred_net_positive_prob.
    config : dict
        Loaded config.yaml dictionary.

    Returns
    -------
    metrics : dict
        Keys: 'income', 'expenses', 'net_positive' — each a metrics dict.
    """
    metrics = {
        "income": regression_metrics(
            aug_features["log_income"].values,
            predictions["pred_log_income"].values,
            model_name="best_income_model",
        ),
        "expenses": regression_metrics(
            aug_features["log_expenses"].values,
            predictions["pred_log_expenses"].values,
            model_name="best_expenses_model",
        ),
        "net_positive": classification_metrics(
            aug_features["net_positive"].values,
            predictions["pred_net_positive_prob"].values,
            model_name="best_net_positive_model",
        ),
    }

    print("\n── August Evaluation Results ───────────────────────────────────")
    m = metrics["income"]
    print(f"\n  Income:       Spearman_r={m['Spearman_r']}  "
          )
    m = metrics["expenses"]
    print(f"  Expenses:     Spearman_r={m['Spearman_r']}  "
          )
    m = metrics["net_positive"]
    print(f"  net_positive: AUC-ROC={m['AUC_ROC']}  F1={m['F1']}  "
          f"Precision={m['Precision']}  Recall={m['Recall']}")

    return metrics


# ── August evaluation plots ───────────────────────────────────────────────────

def _save_fig(fig, path, dpi):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_august_income(aug_features: pd.DataFrame,
                       predictions: pd.DataFrame,
                       config: dict) -> None:
    """
    Predicted vs Actual scatter and residual plot for August income.
    Saved to: {output_dir}/august_income_evaluation.png
    """
    ev      = config.get("evaluation", {})
    out_dir = ev.get("output_dir", "output")
    dpi     = ev.get("plot_dpi", 120)

    y_a = np.expm1(aug_features["log_income"].values)
    y_p = np.expm1(predictions["pred_log_income"].values)
    m   = regression_metrics(aug_features["log_income"].values,
                              predictions["pred_log_income"].values)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Income — August (test set)", fontsize=13)

    lim = max(y_a.max(), y_p.max())
    axes[0].scatter(y_a, y_p, alpha=0.25, s=6, color="teal")
    axes[0].plot([0, lim], [0, lim], "k--", lw=1)
    axes[0].set_title(f"Predicted vs Actual\nr={m['Spearman_r']}  RMSE={m['RMSE']}", fontsize=10)
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")

    axes[1].scatter(y_p, y_a - y_p, alpha=0.25, s=6, color="teal")
    axes[1].axhline(0, color="black", lw=1, linestyle="--")
    axes[1].set_title("Residuals (Actual − Predicted)", fontsize=10)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual − Predicted")

    plt.tight_layout()
    _save_fig(fig, os.path.join(out_dir, "august_income_evaluation.png"), dpi)


def plot_august_expenses(aug_features: pd.DataFrame,
                         predictions: pd.DataFrame,
                         config: dict) -> None:
    """
    Predicted vs Actual scatter and residual plot for August expenses.
    Saved to: {output_dir}/august_expenses_evaluation.png
    """
    ev      = config.get("evaluation", {})
    out_dir = ev.get("output_dir", "output")
    dpi     = ev.get("plot_dpi", 120)

    y_a = np.expm1(aug_features["log_expenses"].values)
    y_p = np.expm1(predictions["pred_log_expenses"].values)
    m   = regression_metrics(aug_features["log_expenses"].values,
                              predictions["pred_log_expenses"].values)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Expenses — August (test set)", fontsize=13)

    lim = max(y_a.max(), y_p.max())
    axes[0].scatter(y_a, y_p, alpha=0.25, s=6, color="teal")
    axes[0].plot([0, lim], [0, lim], "k--", lw=1)
    axes[0].set_title(f"Predicted vs Actual\nr={m['Spearman_r']}  RMSE={m['RMSE']}", fontsize=10)
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")

    axes[1].scatter(y_p, y_a - y_p, alpha=0.25, s=6, color="teal")
    axes[1].axhline(0, color="black", lw=1, linestyle="--")
    axes[1].set_title("Residuals (Actual − Predicted)", fontsize=10)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual − Predicted")

    plt.tight_layout()
    _save_fig(fig, os.path.join(out_dir, "august_expenses_evaluation.png"), dpi)


def _plot_threshold_analysis(ax, y_true, y_prob, color, label):
    """
    Plots Precision, Recall, F1 vs threshold on ax.
    Adds vertical dashed lines at 0.5, 0.7, 0.8.
    """
    from sklearn.metrics import precision_score, recall_score, f1_score
    thresholds = np.linspace(0.01, 0.99, 200)
    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred, zero_division=0))
        f1s.append(f1_score(y_true, y_pred, zero_division=0))

    ax.plot(thresholds, precisions, color=color,  linestyle="-",  label=f"Precision ({label})")
    ax.plot(thresholds, recalls,    color=color,  linestyle="--", label=f"Recall ({label})")
    ax.plot(thresholds, f1s,        color=color,  linestyle=":",  label=f"F1 ({label})")

    for t, tc in [(0.5, "grey"), (0.7, "orange"), (0.8, "red")]:
        ax.axvline(t, color=tc, lw=1, linestyle="--", alpha=0.7, label=f"t={t}")


def plot_august_net_positive(aug_features: pd.DataFrame,
                              predictions: pd.DataFrame,
                              config: dict) -> None:
    """
    ROC curve, PR curve, and threshold analysis for August net_positive.
    Threshold analysis shows Precision / Recall / F1 at t=0.5, 0.7, 0.8.
    Saved to: {output_dir}/august_net_positive_evaluation.png
    """
    ev      = config.get("evaluation", {})
    out_dir = ev.get("output_dir", "output")
    dpi     = ev.get("plot_dpi", 120)

    y_true = aug_features["net_positive"].values
    y_prob = predictions["pred_net_positive_prob"].values
    m      = classification_metrics(y_true, y_prob)

    fpr, tpr, _   = roc_curve(y_true, y_prob)
    prec, rec, _  = precision_recall_curve(y_true, y_prob)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("net_positive — August (test set)", fontsize=13)

    axes[0].plot(fpr, tpr, color="teal", label=f"AUC={m['AUC_ROC']:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("ROC Curve", fontsize=11)
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].legend(fontsize=9)

    axes[1].plot(rec, prec, color="teal", label=f"AP={m['AUC_PR']:.3f}")
    axes[1].set_title("PR Curve", fontsize=11)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=9)

    _plot_threshold_analysis(axes[2], y_true, y_prob, "teal", "best model")
    axes[2].set_title("Precision / Recall / F1 vs Threshold", fontsize=11)
    axes[2].set_xlabel("Threshold")
    axes[2].set_ylabel("Score")
    axes[2].set_xlim(0, 1)
    axes[2].set_ylim(0, 1)
    axes[2].legend(fontsize=7, ncol=2)

    plt.tight_layout()
    _save_fig(fig, os.path.join(out_dir, "august_net_positive_evaluation.png"), dpi)


def plot_august_evaluation(aug_features: pd.DataFrame,
                            predictions: pd.DataFrame,
                            config: dict) -> None:
    """
    Runs all three August evaluation plots:
      august_income_evaluation.png
      august_expenses_evaluation.png
      august_net_positive_evaluation.png
    """
    plot_august_income(aug_features, predictions, config)
    plot_august_expenses(aug_features, predictions, config)
    plot_august_net_positive(aug_features, predictions, config)