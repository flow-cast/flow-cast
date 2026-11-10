# FLOW_Cast v0.1.0 — Stage 1: Transaction Categorization

First release. It answers one question: **where is the user's money going?**

**Live API:** https://flow-cast.onrender.com/api/v1/categorization/U002
Try any user from `U001` to `U040`. (The free Render tier may take ~30 s to wake up on the first request.)

## What it does
For one user, it returns:
- total expenses for the period
- spending per category (amount, share, percentage, transaction count)
- the top spending category
- ML model metrics (`null` if no model has been trained)

## How a transaction gets its category
1. Keep the category already in the data, if it is valid.
2. Otherwise, use the ML model (TF-IDF + Logistic Regression), if one is loaded.
3. Otherwise, match merchant/description keywords from `configs/categorization_config.yaml`.
4. Otherwise, label it `Other`.

Rules applied before aggregation:
- Transfers are never counted as income or spending.
- Refunds are inflows but not income.
- Only the checking account is analysed.

## Example response
```bash
curl https://flow-cast.onrender.com/api/v1/categorization/U002
```
```json
{
  "user_id": "U002",
  "period": {"start": "...", "end": "..."},
  "summary": {"total_spending": 0.0, "...": "..."},
  "top_category": {"name": "Housing", "amount": 0.0, "percentage": 0.0},
  "categories": [
    {"category": "Housing", "total": 0.0, "transaction_count": 0, "share": 0.0, "percentage": 0.0}
  ],
  "model_metrics": {"final_model": "...", "accuracy": 0.0, "f1_weighted": 0.0}
}
```
(Values above are placeholders; call the endpoint for real numbers.)

## Run locally
```bash
# Train the model (EDA + baseline + tuned model, saves model, metrics, charts)
python scripts/train_categorization_model.py

# Print a user's categorization in the terminal
python scripts/show_categorization.py --user-id U001 --days 30

# Run the tests
pytest tests/unit/test_categorization.py
```

## What was added in this release
| Area | Files |
|---|---|
| Config | `configs/categorization_config.yaml` (flow classes, category groups, keyword rules, ML settings) |
| Pipeline | `src/flow_cast/stages/stage_1_categorization/` (resolver, ML model, aggregator, EDA, charts, service) |
| API | `GET /api/v1/categorization/{user_id}` and its response schema |
| Scripts | `train_categorization_model.py`, `show_categorization.py` |
| Charts | `reports/figures/stage_1_categorization/` (category counts, spending, amount distribution, metrics, confusion matrix) |
| Tests | `tests/unit/test_categorization.py` |

More detail: [stage_1_categorization.md](stage_1_categorization.md)

## Known limitation
The dataset is synthetic and every merchant maps to exactly one category, so the classifier scores ~100%.
This shows the pipeline works, not that it would handle real, messy merchant names.

## Not in this release
Stage 2 (Insights), Stage 3 (Cashflow Forecast) and Stage 4 (Risk Status).
