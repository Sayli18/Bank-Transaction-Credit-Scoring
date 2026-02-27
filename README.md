# NovusBank — User Creditworthiness Case Study

The core objective is user creditworthiness assessment: forecast each user's future financial position from their transaction history to support better credit decisions and personalised financial insights.

Three things are predicted for each user every month:

| Target | Type | Description |
|---|---|---|
| `income` | Regression | Predicted monthly income (EUR) |
| `expenses` | Regression | Predicted monthly expenses (EUR) |
| `net_positive` | Classification | Does this user reliably have money left over? P(income > expenses) |

**Data:** 408k transactions, 10k users, February–July 2016.
**Holdout:** August 2016 — same users, prior history available.
**Unit of analysis:** User-month, 44,214 rows after aggregation.

---

## Setup

Requires [uv](https://docs.astral.sh/uv/). Install with Homebrew if you don't have it:

```bash
brew install uv
```

Then install dependencies and activate the environment:

```bash
uv sync
source .venv/bin/activate
```

---

## Running

Run the full pipeline end-to-end (data prep → training → August inference):

```bash
uv run main.py
```

Or run each stage separately:

```bash
uv run src/pipelines/data_pipeline.py       # raw CSVs → feature matrix
uv run src/pipelines/training_pipeline.py   # feature matrix → trained models
uv run src/pipelines/inference_pipeline.py  # REQUIREMENT 3: August predictions + evaluation
```

Skip evaluation plots on inference (e.g. no ground truth available):

```bash
uv run src/pipelines/inference_pipeline.py --no-evaluate
```

---

## Project Structure

```
fintech-credit-signals/
├── config/
│   └── config.yaml              # all paths, features, model params, tuning config
├── data/
│   ├── raw/                     # original transaction CSVs
│   ├── processed/               # feature matrices written by data pipeline
│   └── test/                    # august holdout CSV
├── models/                      # saved joblib models (written by training pipeline)
├── output/                      # evaluation plots (written by training pipeline)
├── src/
│   ├── components/
│   │   ├── data_loader.py       # loads and merges raw CSVs
│   │   ├── preprocessing.py     # creates monthly income/expense targets
│   │   ├── feature_engg.py      # volume, type mix, MCC mix, lag features
│   │   ├── train.py             # CV, Optuna tuning, model training, model saving
│   │   ├── evaluation.py        # metrics and evaluation plots
│   │   └── predict.py           # builds August features, runs inference, plots
│   └── pipelines/
│       ├── data_pipeline.py
│       ├── training_pipeline.py
│       └── inference_pipeline.py
└── main.py                      # runs all three stages in sequence
```

---

## Pipeline

**Stage 1 — Data**
Loads raw transactions, parses dates, creates monthly income/expense aggregates, engineers ~35 features per user-month (volume, transaction type mix, MCC spend mix, transaction gap stats), and builds lag-1 and expanding mean/std features so the model only sees prior months at prediction time.

**Stage 2 — Training**
Optuna tunes LightGBM and XGBoost separately for regression and classification (20 trials each). Models are evaluated with expanding window CV (Mar→Apr, Mar–Apr→May, Mar–May→Jun) and a final holdout (Mar–Jun→Jul). The best model per target is retrained on all months (Feb–Jul) and saved to `models/`.

**Stage 3 — Inference**
Combines training + August transactions, runs the full feature pipeline so lag features for August are populated from July naturally, then predicts with the saved models. Produces predictions for all 10k users and evaluation plots.

---

## Features

All features are built from prior months only — no current-month income or expenses are used as inputs, so there is no leakage. The model sees 32 features grouped into 6 categories.

**Income & expense history**
| Feature | Description |
|---|---|
| Log Income (lag 1) | Last month's income, log scale |
| Log Expenses (lag 1) | Last month's expenses, log scale |
| Avg Log Income (expanding) | User's mean income across all prior months |
| Avg Log Expenses (expanding) | User's mean expenses across all prior months |
| Std Income (expanding) | How variable the user's income has been |
| Std Expenses (expanding) | How variable the user's expenses have been |
| Net Cashflow Positive (lag 1) | Was last month's income > expenses? |
| Income Present (lag 1) | Did the user receive any income last month? |
| Expense Present (lag 1) | Did the user have any expenses last month? |
| # Income Months So Far | How many months the user has had income |
| # Expense Months So Far | How many months the user has had expenses |
| Expense Ratio | Last month's expenses relative to the user's own average |

**Transaction volume** (all lag-1)
| Feature | Description |
|---|---|
| Log Avg Tx Amount | Average transaction size last month |
| # Income Tx | Number of incoming transactions |
| # Expense Tx | Number of outgoing transactions |
| Log Max Tx Amount | Largest single transaction |
| Log Median Tx Amount | Median transaction size |
| CV Tx Amount | Coefficient of variation — how spread out transaction sizes were |
| Log Max Income Tx | Largest single incoming transaction (salary proxy) |

**Income type mix** (lag-1, % of total income)

Transaction type codes: CT = credit transfer, DR = direct credit, BBU = bank-to-bank transfer in.

| Feature | Description |
|---|---|
| CT % Income | Share of income via credit transfer |
| DR % Income | Share of income via direct credit |

**Expense type mix** (lag-1, % of total expenses)

Transaction type codes: PT = payment transfer, DT = debit transfer, DD = direct debit, FT = foreign transfer, BUB = bank-to-bank transfer out.

| Feature | Description |
|---|---|
| PT % Expense | Share of expenses via payment transfer |
| DT % Expense | Share of expenses via debit transfer |
| DD % Expense | Share of expenses via direct debit |
| FT % Expense | Share of expenses via foreign transfer |
| BUB % Expense | Share of expenses via bank-to-bank transfer out |

**MCC spend mix** (lag-1)
| Feature | Description |
|---|---|
| Essential Spend % | Share of card spend on essential MCC groups (groceries, utilities, health etc.) |

**Transaction timing** (lag-1)
| Feature | Description |
|---|---|
| Avg Days Between Tx | Typical gap between transactions |
| Std Days Between Tx | How consistent the timing is |
| Min Days Between Tx | Shortest gap — captures same-day bursts |
| Max Days Between Tx | Longest quiet stretch in the month |

**Seasonality**
| Feature | Description |
|---|---|
| Month | Calendar month (1–12) |

---

## Configuration

Everything is controlled from `config/config.yaml`:

- `data_paths.test_data` — path to the August holdout CSV
- `training.tree_features` — feature list with display labels for plots
- `tuning.enabled` — set to `false` to skip Optuna and use the params in `lgbm_params` / `xgb_params`
- `tuning.n_trials` — number of Optuna trials per study (20 by default)
- `evaluation.output_dir` — where plots are saved

#### To use a different August file, update `data_paths.test_data` and drop the CSV in `data/test/`.

---

## Results

July holdout (model selection) vs August holdout (IMPORTANT NOTE:August data is synthetically created for dry run):

| Target | Metric | July | August |
|---|---|---|---|
| Income | Spearman_r | 0.47 | 0.51 |
| Expenses | Spearman_r | 0.71 | 0.68 |
| net_positive | AUC-ROC | 0.61 | 0.53 |

Expenses predicts well. Income is harder — it's less frequent and more variable across users. Net cash flow classification is weak at AUC 0.53 on August, partly because the model was retrained through July and the signal is noisy without balance or overdraft history features.

---

## Outputs

After a full run, the `output/` folder contains:

```
income_evaluation.png               # predicted vs actual + residuals (July holdout)
expenses_evaluation.png
net_positive_evaluation.png         # ROC, PR curve, threshold analysis (July holdout)
income_feature_importance.png       # top-10 features for best income model
expenses_feature_importance.png
net_positive_feature_importance.png
august_income_evaluation.png        # same plots for August
august_expenses_evaluation.png
august_net_positive_evaluation.png
```# Bank-Transaction-Credit-Scoring
