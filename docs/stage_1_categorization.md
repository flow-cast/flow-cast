# Stage 1 — Categorization: where is the money going?

## What it produces
Total expenses, spending per category (amount, share, percentage), the top category, the transactions
behind them, charts, and (only when a model was trained) real ML metrics.

## Rules
- `TransactionClassifier` maps `transaction_type` to a flow class (income / expense / transfer / refund) and
  `category` to a group (fixed / essential / discretionary), from `configs/categorization_config.yaml`.
- Transfers are not income or spending; refunds are inflows but not income. Only the checking account is
  analysed (savings rows are the mirror leg of transfers). Amounts are positive in the dataset.
- Always filtered to one user, and optionally to a period (`start`/`end`, or `days` = last N days).
- Final category: existing category → ML model (if given) → keyword rules → `Other`.

## Modules (`src/flow_cast/stages/stage_1_categorization/`)
| File | Job |
|---|---|
| `filters.py` | user, account, date filters |
| `transaction_classifier.py` | flow class + category group |
| `category_resolver.py` | `final_category` for every row |
| `category_model.py` | TF-IDF + Logistic Regression: train, evaluate, tune, save/load |
| `category_aggregator.py` | totals, percentages, top category |
| `spending_calculator.py` | income / spending / refund totals |
| `eda.py`, `charts.py` | EDA numbers and matplotlib charts |
| `service.py` | runs the steps in order |

## ML model
`python scripts/train_categorization_model.py` runs EDA, trains a baseline and a tuned model (3-fold CV on the
training split only), scores both once on a stratified 20% test set, and saves the model, metrics
(`artifacts/metadata/categorization_metrics.json`) and charts (`reports/figures/stage_1_categorization/`).

**Caveat:** in this synthetic dataset every merchant maps to exactly one category, and description equals
merchant, so the classifier scores ~100%. That shows the pipeline works; it does not show the model would
handle real, messy merchant names.

## Output
`CategorizationResult.to_response()` returns `stage, user_id, period, total_expenses, top_category,
categories[{name, amount, percentage}], model_metrics`. `model_metrics` is `null` unless a model was trained.
