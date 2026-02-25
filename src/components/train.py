"""
train.py

Trains LightGBM and XGBoost models for income, expense, and net_positive prediction
via expanding window cross-validation, and does optional Optuna hyperparameter tuning,
and final retraining on all available months (3-7) before saving to disk.

Functions

make_lgbm_regressor      : builds a LightGBMRegressor from config params
make_xgb_regressor       : builds an XGBRegressor from config params
make_lgbm_classifier     : builds a LGBMClassifier from config params (with clf fallback)
make_xgb_classifier      : builds an XGBClassifier from config params (with clf fallback)

cv_regression            : expanding window CV + holdout evaluation for regression targets
cv_classification        : expanding window CV + holdout evaluation for net_positive

tune_all_models          : Optuna Bayesian search for regression and classification params

train_all_models         : orchestrates tuning, CV, and holdout across all targets/models

save_best_models         : selects best model per target, retrains on all months, saves joblib

"""
import os
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING) 
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.components.evaluation import regression_metrics, classification_metrics  # noqa: F401


# ── Feature name helpers ───────────────────────────────────────────────────────

def _feat_cols(config: dict) -> list:
    """Returns column names from tree_features config (used to slice the DataFrame)."""
    return [list(f.keys())[0] for f in config["training"]["tree_features"]]


def _feat_labels(config: dict) -> list:
    """Returns display labels from tree_features config (used for plot axis labels)."""
    return [list(f.values())[0] for f in config["training"]["tree_features"]]


# ── Model factories ───────────────────────────────────────────────────────────

def make_lgbm_regressor(config: dict) -> lgb.LGBMRegressor:
    p  = config["training"]["lgbm_params"]
    rs = config["training"]["random_state"]
    return lgb.LGBMRegressor(**p, verbose=-1, random_state=rs) # (hyperparameters, silent tr logs,rs)


def make_xgb_regressor(config: dict) -> xgb.XGBRegressor:
    p  = config["training"]["xgb_params"]
    rs = config["training"]["random_state"]
    return xgb.XGBRegressor(**p, verbosity=0, random_state=rs) # (hyperparameters, silent tr logs,rs)


def make_lgbm_classifier(config: dict) -> lgb.LGBMClassifier:
    # Use tuned clf params if available, otherwise fall back to lgbm_params
    p  = config["training"].get("lgbm_clf_params", config["training"]["lgbm_params"]) #lgbm_clf_params: best params for classification (net_positive), .get(): fall back: if tuning is disabled or hasn't run yet, the classifier just uses the set params as areasonable default instead of crashing.
    rs = config["training"]["random_state"]
    return lgb.LGBMClassifier(**p, verbose=-1, random_state=rs)


def make_xgb_classifier(config: dict) -> xgb.XGBClassifier:
    # Use tuned clf params if available, otherwise fall back to xgb_params
    p  = config["training"].get("xgb_clf_params", config["training"]["xgb_params"])
    rs = config["training"]["random_state"]
    return xgb.XGBClassifier(**p, verbosity=0, random_state=rs, eval_metric="logloss")


# ── CV runners ────────────────────────────────────────────────────────────────

def cv_regression(df: pd.DataFrame, model_fn, feature_cols: list,
                  target_col: str, config: dict):
    """
    Expanding window CV for regression.

    Returns
    -------
    fold_results : list of metric dicts, one per fold
    cv_avg       : dict of CV-averaged metrics
    holdout_m    : dict of holdout metrics
    final_model  : model trained on all training months
    y_true       : holdout ground-truth (log scale)
    y_pred       : holdout predictions (log scale)
    """
    cv_folds    = [(f["train_months"], f["val_month"]) for f in config["training"]["cv_folds"]]# read cv fold definitions from config train->val 3->4, 3,5->5 and so on
    holdout_cfg = config["training"]["holdout"]  # holdout fold 3,4,5,6->7

    fold_results = []
    for i, (train_months, val_month) in enumerate(cv_folds, 1):  # for each fold: filter df to tr and val months, tr a fresh model, predict on val & compute metrics, get 3 metrics dicts
        tr = df[df["month"].isin(train_months)]
        vl = df[df["month"] == val_month]
        m  = model_fn()
        m.fit(tr[feature_cols], tr[target_col])
        y_pred = m.predict(vl[feature_cols])
        fold_results.append(
            regression_metrics(vl[target_col].values, y_pred, f"Fold {i} (val={val_month})")
        ) 

    cv_avg = {k: round(float(np.mean([r[k] for r in fold_results])), 4)
              for k in fold_results[0] if k != "model"}
    cv_avg["model"] = "CV_avg" # get the avg metric of the 3 folds

    tr_h = df[df["month"].isin(holdout_cfg["train_months"])] # same for holdout
    vl_h = df[df["month"] == holdout_cfg["val_month"]]
    final_model  = model_fn()
    final_model.fit(tr_h[feature_cols], tr_h[target_col])
    holdout_pred = final_model.predict(vl_h[feature_cols])
    holdout_m    = regression_metrics(vl_h[target_col].values, holdout_pred, "Holdout (Jul)")

    return fold_results, cv_avg, holdout_m, final_model, vl_h[target_col].values, holdout_pred


def cv_classification(df: pd.DataFrame, model_fn, feature_cols: list, config: dict):
    """
    Expanding window CV for binary classification.

    Returns
    -------
    fold_results : list of metric dicts, one per fold
    cv_avg       : dict of CV-averaged metrics
    holdout_m    : dict of holdout metrics
    final_model  : model trained on all training months
    y_true       : holdout ground-truth labels
    y_prob       : holdout predicted probabilities
    """
    target_col  = config["training"]["classification_target"]
    cv_folds    = [(f["train_months"], f["val_month"]) for f in config["training"]["cv_folds"]]
    holdout_cfg = config["training"]["holdout"]

    fold_results = []
    for i, (train_months, val_month) in enumerate(cv_folds, 1):
        tr = df[df["month"].isin(train_months)]
        vl = df[df["month"] == val_month]
        m  = model_fn()
        m.fit(tr[feature_cols], tr[target_col])
        y_prob = m.predict_proba(vl[feature_cols])[:, 1]
        fold_results.append(
            classification_metrics(vl[target_col].values, y_prob, f"Fold {i} (val={val_month})")
        )

    cv_avg = {k: round(float(np.mean([r[k] for r in fold_results])), 4)
              for k in fold_results[0] if k != "model"}
    cv_avg["model"] = "CV_avg"

    tr_h = df[df["month"].isin(holdout_cfg["train_months"])]
    vl_h = df[df["month"] == holdout_cfg["val_month"]]
    final_model  = model_fn()
    final_model.fit(tr_h[feature_cols], tr_h[target_col])
    holdout_prob = final_model.predict_proba(vl_h[feature_cols])[:, 1]
    holdout_m    = classification_metrics(vl_h[target_col].values, holdout_prob, "Holdout (Jul)")

    return fold_results, cv_avg, holdout_m, final_model, vl_h[target_col].values, holdout_prob


# ── Hyperparameter tuning (Optuna) ────────────────────────────────────────────

def _sample_params(trial: optuna.Trial, search_space: dict) -> dict:   # function to enter the fn tune_all_models
    """Samples one set of hyperparameters from the config search space definition."""
    params = {}
    for name, spec in search_space.items():
        t = spec["type"]
        if t == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"])
        elif t == "float":
            params[name] = trial.suggest_float(
                name, spec["low"], spec["high"], log=spec.get("log", False)
            )
    return params


def _cv_avg_spearman(df: pd.DataFrame, model_fn, feature_cols: list,       # function to enter the fn tune_all_models
                     target_col: str, config: dict) -> float:
    """Returns CV-average Spearman_r for a regression model (higher = better)."""
    cv_folds = [(f["train_months"], f["val_month"]) for f in config["training"]["cv_folds"]] # called 20 times with diff parameter combos
    scores = []
    for train_months, val_month in cv_folds:
        tr = df[df["month"].isin(train_months)]
        vl = df[df["month"] == val_month]
        m  = model_fn()
        m.fit(tr[feature_cols], tr[target_col])
        y_pred = np.clip(m.predict(vl[feature_cols]), 0, None)
        scores.append(spearmanr(np.expm1(vl[target_col].values), np.expm1(y_pred))[0])
    return float(np.mean(scores))


def _cv_avg_auc(df: pd.DataFrame, model_fn, feature_cols: list, config: dict) -> float:    # function to enter the fn tune_all_models
    """Returns CV-average AUC-ROC for a classification model (higher = better)."""
    target_col = config["training"]["classification_target"]
    cv_folds   = [(f["train_months"], f["val_month"]) for f in config["training"]["cv_folds"]]
    scores = []
    for train_months, val_month in cv_folds:
        tr = df[df["month"].isin(train_months)]
        vl = df[df["month"] == val_month]
        m  = model_fn()
        m.fit(tr[feature_cols], tr[target_col])
        y_prob = m.predict_proba(vl[feature_cols])[:, 1]
        scores.append(roc_auc_score(vl[target_col].values, y_prob))
    return float(np.mean(scores))


def tune_all_models(df: pd.DataFrame, config: dict) -> dict:
    """
    Runs Optuna Bayesian search for LightGBM and XGBoost hyperparameters.

    Regression tuning uses config['tuning']['regression_tune_target'] as the
    reference target (default: log_income) and optimises CV-average Spearman_r.

    Classification tuning optimises CV-average AUC-ROC.

    Returns
    
    dict with keys 'lgbm_params' and 'xgb_params' containing the best params found.
    Also updates config['training']['lgbm_params'] and ['xgb_params'] in-place.
    """
    feats      = _feat_cols(config)
    n_trials   = config["tuning"]["n_trials"]
    rs         = config["training"]["random_state"]
    reg_target = config["tuning"]["regression_tune_target"]
    lgbm_ss    = config["tuning"]["lgbm_search_space"]
    xgb_ss     = config["tuning"]["xgb_search_space"]
    clf_target = config["training"]["classification_target"]

    best_params = {}

    # ── LightGBM regression ───────────────────────────────────────────────────
    print(f"Tuning LightGBM (regression, target={reg_target}) — {n_trials} trials...")

    def lgbm_reg_objective(trial):
        p = _sample_params(trial, lgbm_ss)
        fn = lambda: lgb.LGBMRegressor(**p, verbose=-1, random_state=rs)
        return _cv_avg_spearman(df, fn, feats, reg_target, config)

    study_lgbm_reg = optuna.create_study(direction="maximize",
                                          sampler=optuna.samplers.TPESampler(seed=rs)) # bayesian sampler each trials learns from previous results to pick promising param combos unlike ramdom search
    study_lgbm_reg.optimize(lgbm_reg_objective, n_trials=n_trials)
    best_lgbm = study_lgbm_reg.best_params
    print(f"  Best LGBM Spearman_r (CV): {study_lgbm_reg.best_value:.4f}")
    print(f"  Best LGBM params: {best_lgbm}")

    # ── XGBoost regression ────────────────────────────────────────────────────
    print(f"Tuning XGBoost (regression, target={reg_target}) — {n_trials} trials...")

    def xgb_reg_objective(trial):
        p = _sample_params(trial, xgb_ss)
        fn = lambda: xgb.XGBRegressor(**p, verbosity=0, random_state=rs)
        return _cv_avg_spearman(df, fn, feats, reg_target, config)

    study_xgb_reg = optuna.create_study(direction="maximize",
                                         sampler=optuna.samplers.TPESampler(seed=rs))
    study_xgb_reg.optimize(xgb_reg_objective, n_trials=n_trials)
    best_xgb = study_xgb_reg.best_params
    print(f"  Best XGB Spearman_r (CV): {study_xgb_reg.best_value:.4f}")
    print(f"  Best XGB params: {best_xgb}")

    # ── LightGBM classification ───────────────────────────────────────────────
    print(f"Tuning LightGBM (classification, target={clf_target}) — {n_trials} trials...")

    def lgbm_clf_objective(trial):
        p = _sample_params(trial, lgbm_ss)
        fn = lambda: lgb.LGBMClassifier(**p, verbose=-1, random_state=rs)
        return _cv_avg_auc(df, fn, feats, config)

    study_lgbm_clf = optuna.create_study(direction="maximize",
                                          sampler=optuna.samplers.TPESampler(seed=rs))
    study_lgbm_clf.optimize(lgbm_clf_objective, n_trials=n_trials)
    best_lgbm_clf = study_lgbm_clf.best_params
    print(f"  Best LGBM AUC-ROC (CV): {study_lgbm_clf.best_value:.4f}")

    # ── XGBoost classification ────────────────────────────────────────────────
    print(f"Tuning XGBoost (classification, target={clf_target}) — {n_trials} trials...")

    def xgb_clf_objective(trial):
        p = _sample_params(trial, xgb_ss)
        fn = lambda: xgb.XGBClassifier(**p, verbosity=0, random_state=rs, eval_metric="logloss")
        return _cv_avg_auc(df, fn, feats, config)

    study_xgb_clf = optuna.create_study(direction="maximize",
                                         sampler=optuna.samplers.TPESampler(seed=rs))
    study_xgb_clf.optimize(xgb_clf_objective, n_trials=n_trials)
    best_xgb_clf = study_xgb_clf.best_params
    print(f"  Best XGB AUC-ROC (CV): {study_xgb_clf.best_value:.4f}")

    # ── Update config in-place ────────────────────────────────────────────────
    # Regression params take priority; classification results stored separately
    config["training"]["lgbm_params"]     = best_lgbm
    config["training"]["xgb_params"]      = best_xgb
    config["training"]["lgbm_clf_params"] = best_lgbm_clf
    config["training"]["xgb_clf_params"]  = best_xgb_clf

    best_params = {
        "lgbm_params":     best_lgbm,
        "xgb_params":      best_xgb,
        "lgbm_clf_params": best_lgbm_clf,
        "xgb_clf_params":  best_xgb_clf,
    }
    print("\nTuning complete. Config updated with best params.")
    return best_params


# ── Main training orchestrator ────────────────────────────────────────────────

def train_all_models(df: pd.DataFrame, config: dict) -> dict:  # runs over all targers for both models. run cv+holdout for each, collects ytrue,ypred,yprob for july plots. colls holdout metrics to decide which model wins in save best model
    """
    Trains all regression and classification models via expanding window CV.

    Regression  : LightGBM, XGBoost  →  log_income, log_expenses
    Classification: LightGBM, XGBoost         →  net_positive

    Returns
    -------
    dict with keys 'income', 'expenses', 'net_positive'.
    Each value is a dict keyed by model name containing:
      cv, holdout, y_true, y_pred (regression) / y_prob (classification), model
    """
    # ── Optional tuning ───────────────────────────────────────────────────────
    if config.get("tuning", {}).get("enabled", True):
        print("tuning.enabled=true — running Optuna before training...\n")
        tune_all_models(df, config)   # updates config in-place

    feats       = _feat_cols(config)
    reg_targets = config["training"]["regression_targets"]
    clf_target  = config["training"]["classification_target"]

    regression_models = {
        "LightGBM": lambda: make_lgbm_regressor(config),
        "XGBoost":  lambda: make_xgb_regressor(config),
    }
    clf_models = {
        "LightGBM": lambda: make_lgbm_classifier(config),
        "XGBoost":  lambda: make_xgb_classifier(config),
    }

    results = {}

    # ── Regression ────────────────────────────────────────────────────────────
    for target in reg_targets:
        label = target.replace("log_", "")          # 'income' or 'expenses'
        print(f"\n{'='*60}\nTARGET: {target}\n{'='*60}")
        store = {}

        for name, fn in regression_models.items():
            print(f"  Training {name}...", end=" ", flush=True)
            _, cv_avg, holdout, model, y_true, y_pred = cv_regression(
                df, fn, feats, target, config
            )
            store[name] = dict(cv=cv_avg, holdout=holdout,
                               y_true=y_true, y_pred=y_pred, model=model)
            print(f"Holdout Spearman_r={holdout['Spearman_r']:.4f}  RMSE=€{holdout['RMSE']:.1f}")

        _print_regression_table(store, label)
        results[label] = store

    # ── Classification ────────────────────────────────────────────────────────
    print(f"\n{'='*60}\nTARGET: {clf_target}\n{'='*60}")
    clf_store = {}

    for name, fn in clf_models.items():
        print(f"  Training {name}...", end=" ", flush=True)
        _, cv_avg, holdout, model, y_true, y_prob = cv_classification(
            df, fn, feats, config
        )
        clf_store[name] = dict(cv=cv_avg, holdout=holdout,
                               y_true=y_true, y_prob=y_prob, model=model)
        print(f"Holdout AUC={holdout['AUC_ROC']:.4f}  F1={holdout['F1']:.4f}")

    _print_classification_table(clf_store)
    results[clf_target] = clf_store

    return results


# ── Model persistence ─────────────────────────────────────────────────────────

def save_best_models(results: dict, df: pd.DataFrame, config: dict) -> None:
    """
    Saves the best model for each target to disk as joblib files.

    Best model selection:
      income / expenses : highest Spearman_r on holdout
      net_positive      : highest AUC-ROC on holdout

    Each selected model is retrained on ALL available months (CV + holdout)
    before saving, so inference uses every labelled row.

    Files written (to config['evaluation']['model_dir']):
      best_income_model.joblib
      best_expenses_model.joblib
      best_net_positive_model.joblib
    """
    model_dir = config.get("evaluation", {}).get("model_dir", "models")
    os.makedirs(model_dir, exist_ok=True)
    feats = _feat_cols(config)

    model_factories = {
        "income":       {"LightGBM": make_lgbm_regressor, "XGBoost": make_xgb_regressor},
        "expenses":     {"LightGBM": make_lgbm_regressor, "XGBoost": make_xgb_regressor},
        "net_positive": {"LightGBM": make_lgbm_classifier, "XGBoost": make_xgb_classifier},
    }

    targets = [
        ("income",       "Spearman_r", "log_income",   "best_income_model.joblib"),
        ("expenses",     "Spearman_r", "log_expenses",  "best_expenses_model.joblib"),
        ("net_positive", "AUC_ROC",    "net_positive",  "best_net_positive_model.joblib"),
    ]

    for key, metric, target_col, filename in targets:
        store = results.get(key, {})
        if not store:
            continue
        ho   = pd.DataFrame([v["holdout"] for v in store.values()], index=store.keys())
        best = ho[metric].idxmax()

        # Retrain on all months so the saved model has seen every labelled row
        final = model_factories[key][best](config) # winning model
        final.fit(df[feats], df[target_col]) # fits it on all rows in df (months 3–7)

        path = os.path.join(model_dir, filename)
        joblib.dump(final, path)
        print(f"  Saved {key} best model ({best}, retrained on all months) → {path}")


# ── Print helpers ─────────────────────────────────────────────────────────────

def _print_regression_table(store: dict, label: str) -> None:
    cv_df = pd.DataFrame([v["cv"]      for v in store.values()],
                          index=store.keys()).drop(columns="model")
    ho_df = pd.DataFrame([v["holdout"] for v in store.values()],
                          index=store.keys()).drop(columns="model")
    best  = ho_df["Spearman_r"].idxmax()

    print(f"\n── {label.upper()}  CV-average ──────────────────────────────────────")
    print(cv_df.to_string())
    print(f"\n── {label.upper()}  Holdout (July) ──────────────────────────────────")
    print(ho_df.to_string())
    print(f"\n★ Best (Spearman_r): {best}  "
          f"r={ho_df.loc[best, 'Spearman_r']}  RMSE={ho_df.loc[best, 'RMSE']}")


def _print_classification_table(store: dict) -> None:
    cv_df = pd.DataFrame([v["cv"]      for v in store.values()],
                          index=store.keys()).drop(columns="model")
    ho_df = pd.DataFrame([v["holdout"] for v in store.values()],
                          index=store.keys()).drop(columns="model")
    best  = ho_df["AUC_ROC"].idxmax()

    print(f"\n── NET_POSITIVE  CV-average ──────────────────────────────────────")
    print(cv_df.to_string())
    print(f"\n── NET_POSITIVE  Holdout (July) ──────────────────────────────────")
    print(ho_df.to_string())
    print(f"\n★ Best (AUC-ROC): {best}  "
          f"AUC={ho_df.loc[best, 'AUC_ROC']}  F1={ho_df.loc[best, 'F1']}")