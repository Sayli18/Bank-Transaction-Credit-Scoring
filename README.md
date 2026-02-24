# N26 — User Creditworthiness & Financial Forecasting

## Business Context

N26 wants to offer users the best banking products based on their needs and provide insights into their finances. The core objective is **user creditworthiness assessment**: forecast each user's future financial position from their transaction history to support better credit decisions and personalised financial insights.

**Creditworthiness signal:** 
Creditworthiness is a lender's appraisal of a potential borrower's ability and willingness to repay debts.

In this excercise, we assess creditworthiness using the signal of *user's affordibility of repayments*.
We do three layers of prediction:
Income prediction - does the user, generate income and how much income.
Expense prediction - what are the user's commited outgoings. 
Net cash flow positive - does this user reliably have money left over at the end of the month?

How a lender would use all three together:

High pred_income + Low pred_expenses + High P(net_positive) → Strong affordability
Low pred_income  + High pred_expenses + Low P(net_positive) → Weak affordability

A user is considered creditworthy if their income reliably exceeds their expenses (`income > expenses`). The model outputs a confidence score — `P(net_positive = 1)` — interpreted as *"we classify this user as creditworthy with Z% confidence"*.

**Three prediction targets:**
| Target | Type | Description |
|---|---|---|
| `income` | Regression | Predicted monthly income (EUR) |
| `expenses` | Regression | Predicted monthly expenses (EUR) |
| `net_positive` | Classification | P(income > expenses) — creditworthiness score |

**Data:** 408k transactions, 10k users, February–July 2016. Holdout: August 2016 (Assumption on holdout: same users, prior history available).

**Unit of Analysis:** User-Month level from February–July 2016, 44214 rows.

---

## Project Structure

```
ml-n26/
├── config/
│   └── config.yaml              # All paths, features, hyperparameters — no hardcoding in code
├── data/
│   ├── raw/                     # Input CSVs (transactions, MCC groups, transaction types)
│   └── processed/               # Output of data pipeline (user-month feature matrix)
├── notebooks/
│   └── explore.ipynb            # EDA, feature engineering exploration, model prototyping
├── src/
│   ├── components/
│   │   ├── data_loader.py       # load_and_merge_data, preprocess_df
│   │   ├── preprocessing.py     # create_monthly_targets, save_processed
│   │   ├── feature_engg.py      # engineer_user_month_features, engineer_tx_gap_features,
│   │   │                        # collapse_and_keep_features, lagged_features
│   │   ├── train.py             # HurdleModel, model factories, cv_regression,
│   │   │                        # cv_classification, tune_all_models, train_all_models
│   │   ├── evaluation.py        # regression_metrics, classification_metrics,
│   │   │                        # print_summary, plot_evaluation
│   │   └── predict.py           # build_august_features, predict, evaluate_on_august
│   └── pipelines/
│       ├── data_pipeline.py     # Orchestrates steps 1–8 of data preparation
│       ├── training_pipeline.py # Data → train → summary → plots
│       └── inference_pipeline.py# Load August CSV → features → predict → evaluate
└── main.py                      # CLI entry point for full pipeline
```

---

## Setup

```bash
# Install dependencies
uv sync

# Activate environment
source .venv/bin/activate
```

---

## Running the Pipeline

## Data Pipeline

### Training only
```bash
python main.py
```

### Training + inference on August data
```bash
python main.py --aug-csv data/raw/august.csv
```

### Training + inference + evaluation (when August ground truth is available)
```bash
python main.py --aug-csv data/raw/august.csv --evaluate
```

### Custom config path
```bash
python main.py --config config/config.yaml --aug-csv data/raw/august.csv
```

### From Python
```python
import yaml
from main import run_full_pipeline

with open("config/config.yaml") as f:
    config = yaml.safe_load(f)

results, predictions, metrics = run_full_pipeline(
    config=config,
    aug_csv_path="data/raw/august.csv",
    evaluate_august=True,
)
```

---

## Modelling Approach

### Feature Engineering (29 features)
| Group | Features |
|---|---|
| Volume | `n_tx`, `avg_tx_amount`, `n_income_tx`, `n_expense_tx` |
| Income type mix | `ct/dr/bbu_pct_income` |
| Expense type mix | `pt/dt/dd/ft/bub/tub_pct_expense` |
| MCC spend mix | `essential_pct`, `non_essential_pct` |
| Transaction gaps | `avg/std/min/max_days_between_tx` |
| Lag features | `income/expenses_lag1/lag2` |
| Expanding stats | `avg/std_income/expense_so_far` |
| Cash flow flag | `net_cashflow_positive_lag1` |
| Calendar | `month` |

All lag and expanding features use `shift(1)` — only prior months are used, no leakage.

### Models
| Target | Models |
|---|---|
| `log_income` | LightGBM, XGBoost, Hurdle (two-stage for zero-inflated income) |
| `log_expenses` | LightGBM, XGBoost, Hurdle |
| `net_positive` | LightGBM, XGBoost |

The **Hurdle model** addresses zero-inflation in income (~25% of user-months have zero income). Stage 1 classifies `P(income > 0)`; Stage 2 regresses `E[log_income | income > 0]`. Final prediction: `log1p(P(>0) × expm1(stage2_pred))`.

### Cross-Validation
Expanding window, 4 folds + 1 holdout (July). Same users appear across folds — the model learns from each user's history, matching the deployment assumption that August users have prior history available.

```
Fold 1: Train Feb       → Val Mar
Fold 2: Train Feb–Mar   → Val Apr
Fold 3: Train Feb–Apr   → Val May
Fold 4: Train Feb–May   → Val Jun
Holdout: Train Feb–Jun  → Val Jul
```

### Metrics
- **Regression:** RMSE (log + original scale), MAE, MAPE%, Spearman r
- **Classification:** AUC-ROC, AUC-PR, F1, Precision, Recall, Log-loss

### Hyperparameter Tuning (optional)
Set `tuning.enabled: true` in `config.yaml` to run Optuna Bayesian search (50 trials by default) before final training. Search spaces for LightGBM and XGBoost are fully defined in config.

---

## Configuration

All parameters live in `config/config.yaml`. Key sections:

| Section | Controls |
|---|---|
| `data_paths` | Input/output file paths |
| `preprocessing` | MCC missing value sentinel |
| `feature_engineering` | Transaction type lists, MCC groups, columns to keep |
| `training` | CV folds, holdout, model hyperparameters, feature list, targets |
| `evaluation` | Output directory, plot filename, DPI, top-N features |
| `tuning` | Enable/disable Optuna, n_trials, search spaces |

---

## Inference on August Data

The `evaluate_on_august()` function accepts August transaction data **in the same CSV format as the training data** and evaluates model performance:

```python
from src.components.predict import evaluate_on_august

predictions, metrics = evaluate_on_august(
    aug_csv_path="data/raw/august.csv",
    history_df=df,        # collapsed Feb–Jul user-month DataFrame
    results=results,      # output of train_all_models()
    config=config,
)
```
## Assumptions made

1. For holdout - same users, prior history available
Cold-start users (not seen in training history) receive `0` for all lag features and are scored using behavioural features from their August transactions alone.
2. n26 internal currency used as amount.