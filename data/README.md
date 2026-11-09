# Data

| Folder | Contents | Tracked? |
|---|---|---|
| `raw/` | Original source datasets. **Read-only** — never overwritten by code. | yes |
| `external/` | Datasets from Kaggle / Hugging Face / etc. Never overwrite FLOW_Cast datasets. | folder only |
| `interim/` | Temporary outputs (cleaned / merged / uploaded files). | folder only |
| `processed/` | Final cleaned datasets ready for analysis. | folder only |
| `features/` | Feature-engineered datasets (`forecast_features.csv`, ...). | folder only |
| `sample/` | Small extract (first 200 transactions of U001) for local dev, demos and frontend work. | yes |

Raw files: `flow_cast_transactions.csv`, `flow_cast_user_profiles.csv`,
`flow_cast_income_bill_schedule.csv`, `flow_cast_daily_forecasting.csv`.
See `README_FLOW_Cast_Dataset.txt` for how the (synthetic) dataset was generated and its methodology notes.

Regenerate everything downstream of `raw/` with `make preprocess`.
