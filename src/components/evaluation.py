"""
evaluation.py

Metric computation, summary printing, and evaluation plots for all model targets.

Functions
    
regression_metrics           : RMSE and Spearman_r on holdout for regression targets
classification_metrics       : AUC-ROC, AUC-PR, F1, Precision, Recall, Log-loss for net_positive
print_summary                : prints CV-average and holdout metric tables for all targets
plot_income_evaluation       : predicted vs actual and residual plots for income
plot_expenses_evaluation     : predicted vs actual and residual plots for expenses
plot_net_positive_evaluation : ROC curve, PR curve, and threshold analysis for net_positive
plot_feature_importance      : top-N feature importance bar charts for the best model per target
plot_evaluation              : runs all plot functions in sequence

"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    log_loss, average_precision_score, roc_curve, precision_recall_curve,
)
from scipy.stats import spearmanr


# ── Metric functions ──────────────────────────────────────────────────────────
# Single source of truth — imported by train.py

def regression_metrics(y_true_log, y_pred_log, model_name: str = "") -> dict:
    """
    Computes regression metrics on both log and original scale.

    Predictions are clipped to >= 0 before back-transforming via expm1.
    MAPE is computed only on non-zero actuals to avoid division by zero.

    Returns dict with: model,  RMSE, Spearman_r
    """
    y_true_log = np.asarray(y_true_log)
    y_pred_log = np.clip(np.asarray(y_pred_log), 0, None)
    y_true     = np.expm1(y_true_log) # log scale transaformed to level 
    y_pred     = np.expm1(y_pred_log) # log scale transaformed to level 

    rmse  = np.sqrt(np.mean((y_true - y_pred) ** 2))
    spear = spearmanr(y_true, y_pred)[0] # corr

    return {
        "model":      model_name,
        "RMSE":       round(rmse, 2),
        "Spearman_r": round(spear, 4),
    }


def classification_metrics(y_true, y_prob, model_name: str = "") -> dict:
    """
    Computes binary classification metrics at threshold 0.5.

    Returns dict with: model, AUC_ROC, AUC_PR, F1, Precision, Recall, Log_loss
    """
    y_pred = (np.asarray(y_prob) >= 0.5).astype(int) # threhold 0.5
    return {
        "model":     model_name,
        "AUC_ROC":   round(roc_auc_score(y_true, y_prob), 4),
        "AUC_PR":    round(average_precision_score(y_true, y_prob), 4),
        "F1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "Log_loss":  round(log_loss(y_true, y_prob), 4),
    }


# ── Summary tables ────────────────────────────────────────────────────────────

def print_summary(results: dict) -> None:
    """
    Prints CV-average and holdout metric tables for all targets and models.

    Parameters
    ----------
    results : dict
        Output of train.train_all_models().
        Keys: 'income', 'expenses', 'net_positive'
    """
    reg_targets = [k for k in results if k != "net_positive"]
    clf_target  = "net_positive"

    for target in reg_targets:
        store = results[target]
        cv_df = pd.DataFrame([v["cv"]      for v in store.values()],
                              index=store.keys()).drop(columns="model")
        ho_df = pd.DataFrame([v["holdout"] for v in store.values()],
                              index=store.keys()).drop(columns="model")
        best  = ho_df["Spearman_r"].idxmax()

        print(f"\n{'='*60}")
        print(f"TARGET: {target.upper()}")
        print(f"{'='*60}")
        print(f"\n── CV-average ──────────────────────────────────────────────")
        print(cv_df.to_string())
        print(f"\n── Holdout (July) ──────────────────────────────────────────")
        print(ho_df.to_string())
        print(f"\n★ Best (Spearman_r): {best}  "
              f"r={ho_df.loc[best, 'Spearman_r']}  RMSE=€{ho_df.loc[best, 'RMSE']}")

    if clf_target in results:
        store = results[clf_target]
        cv_df = pd.DataFrame([v["cv"]      for v in store.values()],
                              index=store.keys()).drop(columns="model")
        ho_df = pd.DataFrame([v["holdout"] for v in store.values()],
                              index=store.keys()).drop(columns="model")
        best  = ho_df["AUC_ROC"].idxmax()

        print(f"\n{'='*60}")
        print(f"TARGET: NET_POSITIVE (creditworthiness classifier)")
        print(f"{'='*60}")
        print(f"\n── CV-average ──────────────────────────────────────────────")
        print(cv_df.to_string())
        print(f"\n── Holdout (July) ──────────────────────────────────────────")
        print(ho_df.to_string())
        print(f"\n★ Best (AUC-ROC): {best}  "
              f"AUC={ho_df.loc[best, 'AUC_ROC']}  F1={ho_df.loc[best, 'F1']}")


# ── Visualisation ─────────────────────────────────────────────────────────────

COLORS = {
    "LightGBM": "teal",
    "XGBoost":  "crimson",
}


def _ev_cfg(config):
    return config.get("evaluation", {})


def _feat_cols(config: dict) -> list:
    """Returns column names from tree_features config."""
    return [list(f.keys())[0] for f in config["training"]["tree_features"]]


def _feat_labels(config: dict) -> list:
    """Returns display labels from tree_features config."""
    return [list(f.values())[0] for f in config["training"]["tree_features"]]


def _save(fig, path, dpi):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_income_evaluation(results: dict, config: dict) -> None:
    """
    Predicted vs Actual and Residual plots for income — one column per model.
    Saved to: {output_dir}/income_evaluation.png
    """
    store = results.get("income", {})
    if not store:
        return

    ho       = pd.DataFrame([v["holdout"] for v in store.values()], index=store.keys())
    best     = ho["Spearman_r"].idxmax()
    n        = len(store)
    ev       = _ev_cfg(config)
    out_dir  = ev.get("output_dir", "output")
    dpi      = ev.get("plot_dpi", 120)

    fig, axes = plt.subplots(2, n, figsize=(6 * n, 10), squeeze=False)
    fig.suptitle("Income — Holdout (July)", fontsize=13)

    for col, (name, s) in enumerate(store.items()):
        y_a  = np.expm1(s["y_true"])
        y_p  = np.expm1(np.clip(s["y_pred"], 0, None))
        star = " ★" if name == best else ""
        c    = COLORS.get(name, "steelblue")

        lim = max(y_a.max(), y_p.max())
        axes[0, col].scatter(y_a, y_p, alpha=0.25, s=6, color=c)
        axes[0, col].plot([0, lim], [0, lim], "k--", lw=1)
        axes[0, col].set_title(
            f"{name}{star}\nr={s['holdout']['Spearman_r']}  RMSE={s['holdout']['RMSE']}",
            fontsize=10)
        axes[0, col].set_xlabel("Actual")
        axes[0, col].set_ylabel("Predicted")

        axes[1, col].scatter(y_p, y_a - y_p, alpha=0.25, s=6, color=c)
        axes[1, col].axhline(0, color="black", lw=1, linestyle="--")
        axes[1, col].set_title(f"Residuals: {name}{star}", fontsize=10)
        axes[1, col].set_xlabel("Predicted")
        axes[1, col].set_ylabel("Actual − Predicted")

    plt.tight_layout()
    _save(fig, os.path.join(out_dir, "income_evaluation.png"), dpi)


def plot_expenses_evaluation(results: dict, config: dict) -> None:
    """
    Predicted vs Actual and Residual plots for expenses — one column per model.
    Saved to: {output_dir}/expenses_evaluation.png
    """
    store = results.get("expenses", {})
    if not store:
        return

    ho      = pd.DataFrame([v["holdout"] for v in store.values()], index=store.keys())
    best    = ho["Spearman_r"].idxmax()
    n       = len(store)
    ev      = _ev_cfg(config)
    out_dir = ev.get("output_dir", "output")
    dpi     = ev.get("plot_dpi", 120)

    fig, axes = plt.subplots(2, n, figsize=(6 * n, 10), squeeze=False)
    fig.suptitle("Expenses — Holdout (July)", fontsize=13)

    for col, (name, s) in enumerate(store.items()):
        y_a  = np.expm1(s["y_true"])
        y_p  = np.expm1(np.clip(s["y_pred"], 0, None))
        star = " ★" if name == best else ""
        c    = COLORS.get(name, "steelblue")

        lim = max(y_a.max(), y_p.max())
        axes[0, col].scatter(y_a, y_p, alpha=0.25, s=6, color=c)
        axes[0, col].plot([0, lim], [0, lim], "k--", lw=1)
        axes[0, col].set_title(
            f"{name}{star}\nr={s['holdout']['Spearman_r']}  RMSE={s['holdout']['RMSE']}",
            fontsize=10)
        axes[0, col].set_xlabel("Actual")
        axes[0, col].set_ylabel("Predicted")

        axes[1, col].scatter(y_p, y_a - y_p, alpha=0.25, s=6, color=c)
        axes[1, col].axhline(0, color="black", lw=1, linestyle="--")
        axes[1, col].set_title(f"Residuals: {name}{star}", fontsize=10)
        axes[1, col].set_xlabel("Predicted")
        axes[1, col].set_ylabel("Actual − Predicted")

    plt.tight_layout()
    _save(fig, os.path.join(out_dir, "expenses_evaluation.png"), dpi)


def _plot_threshold_analysis(ax, y_true, y_prob, color, label):
    """
    Plots Precision, Recall, F1 vs threshold on ax.
    Adds vertical dashed lines at 0.5, 0.7, 0.8.
    """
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

    for t, tc in [(0.5, "grey"), (0.7, "orange"), (0.8, "red")]: # thresholds
        ax.axvline(t, color=tc, lw=1, linestyle="--", alpha=0.7, label=f"t={t}")


def plot_net_positive_evaluation(results: dict, config: dict) -> None:
    """
    ROC curve, PR curve, and threshold analysis for net_positive.
    Threshold analysis shows Precision / Recall / F1 at t=0.5, 0.7, 0.8.
    Saved to: {output_dir}/net_positive_evaluation.png
    """
    store = results.get("net_positive", {})
    if not store:
        return

    ho      = pd.DataFrame([v["holdout"] for v in store.values()], index=store.keys())
    best    = ho["AUC_ROC"].idxmax()
    ev      = _ev_cfg(config)
    out_dir = ev.get("output_dir", "output")
    dpi     = ev.get("plot_dpi", 120)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("net_positive — Holdout (July)", fontsize=13)

    for name, s in store.items():
        star = " ★" if name == best else ""
        c    = COLORS.get(name, "steelblue")

        fpr, tpr, _ = roc_curve(s["y_true"], s["y_prob"])
        axes[0].plot(fpr, tpr, color=c,
                     label=f"{name}{star}  AUC={s['holdout']['AUC_ROC']:.3f}")

        prec, rec, _ = precision_recall_curve(s["y_true"], s["y_prob"])
        axes[1].plot(rec, prec, color=c,
                     label=f"{name}{star}  AP={s['holdout']['AUC_PR']:.3f}")

        _plot_threshold_analysis(axes[2], s["y_true"], s["y_prob"], c, f"{name}{star}")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("ROC Curve", fontsize=11)
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].legend(fontsize=8)

    axes[1].set_title("PR Curve", fontsize=11)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)

    axes[2].set_title("Precision / Recall / F1 vs Threshold", fontsize=11)
    axes[2].set_xlabel("Threshold")
    axes[2].set_ylabel("Score")
    axes[2].set_xlim(0, 1)
    axes[2].set_ylim(0, 1)
    axes[2].legend(fontsize=7, ncol=2)

    plt.tight_layout()
    _save(fig, os.path.join(out_dir, "net_positive_evaluation.png"), dpi)


def plot_feature_importance(results: dict, config: dict) -> None:
    """
    One horizontal bar chart per target showing top-N feature importances
    for the best model of that target.

    Saved to:
      {output_dir}/income_feature_importance.png
      {output_dir}/expenses_feature_importance.png
      {output_dir}/net_positive_feature_importance.png
    """
    ev         = _ev_cfg(config)
    out_dir    = ev.get("output_dir", "output")
    dpi        = ev.get("plot_dpi", 120)
    n_top      = ev.get("n_top_features", 10)
    feat_labels = _feat_labels(config)

    targets = [
        ("income",       "Spearman_r", "teal",    "Income"),
        ("expenses",     "Spearman_r", "teal",    "Expenses"),
        ("net_positive", "AUC_ROC",    "crimson", "net_positive"),
    ]

    for key, metric, color, label in targets:
        store = results.get(key, {})
        if not store:
            continue
        ho   = pd.DataFrame([v["holdout"] for v in store.values()], index=store.keys())
        best = ho[metric].idxmax()
        model = store[best]["model"]

        if not hasattr(model, "feature_importances_"):
            continue

        fi = pd.Series(model.feature_importances_, index=feat_labels).nlargest(n_top) #array of importance scores, one per feature, in the same order as feat_names  

        fig, ax = plt.subplots(figsize=(8, 6))
        fi[::-1].plot(kind="barh", ax=ax, color=color)
        ax.set_title(f"Feature Importance — {label}  ({best} ★)", fontsize=11)
        ax.set_xlabel("Importance")
        plt.tight_layout()
        _save(fig, os.path.join(out_dir, f"{key}_feature_importance.png"), dpi)


def plot_evaluation(results: dict, config: dict) -> None:
    """
    Runs all four evaluation plots:
      income_evaluation.png
      expenses_evaluation.png
      net_positive_evaluation.png
      income_feature_importance.png
      expenses_feature_importance.png
      net_positive_feature_importance.png
    """
    plot_income_evaluation(results, config)
    plot_expenses_evaluation(results, config)
    plot_net_positive_evaluation(results, config)
    plot_feature_importance(results, config)