# Stage 3 — 30-day cashflow forecast

Full analysis, graphs and interpretations: `notebooks/stage_3_forecasting/stage3_forecasting.ipynb`
(figures in `reports/figures/stage_3_forecasting/`). Settings: `configs/model_config.yaml`.

## Design
One ML model predicts `variable_net_cashflow = actual_net − scheduled_net`, where
`scheduled_net = scheduled_inflow − scheduled_outflow`. Everything else is arithmetic:

| Output | Rule |
|---|---|
| forecasted_inflow | scheduled_inflow + max(pred, 0) |
| forecasted_outflow | scheduled_outflow + max(−pred, 0) |
| expected_outflow | scheduled_outflow (scheduled and recurring items only) |
| forecasted_net_cashflow | forecasted_inflow − forecasted_outflow = scheduled_net + pred |
| projected_balance[t] | projected_balance[t−1] + forecasted_net_cashflow[t], starting at the latest checking balance |

| Module (`stages/stage_3_forecasting/`) | Role |
|---|---|
| `historical_cashflow.py` | transactions → daily cashflow, latest balance |
| `target.py` | scheduled / variable separation |
| `forecast_features.py` (+ `features/cashflow_features.py`) | one feature path for training and inference |
| `scheduled_cashflow.py` | daily schedule; monthly projection past its end |
| `baseline.py`, `evaluation.py`, `train.py`, `model.py` | baselines, metrics, training, model factory |
| `predict.py`, `balance_projection.py`, `service.py` | inference and derived outputs |

## Leakage rules
Every lag and rolling feature is shifted by 30 days **before** rolling. Weekday means are at least 35 days old.
Day-of-month means skip two occurrences (the previous month can be only 28 days back); until days 29–31 have
enough history they use the weekday mean. Statistics need a full window, and warm-up rows (119 per user) are
dropped. Tests corrupt all data inside the boundary and require identical features.

## Baseline statement
*How well can FLOW_Cast forecast 30-day-ahead variable net cashflow using only information available 30 days
before the forecast date, without a trained ML model?* Required: naive 30-day lag, 30-day moving average,
lagged weekday mean. Added as a stricter benchmark: lagged **day-of-month mean**.

**Headline score** (defined in config, not an accuracy):
`relative_score = max(0, 100 × (1 − MAE / MAE_schedule_only))`, where `schedule_only` predicts variable = 0.
No 85% target is claimed, and nothing is adjusted to reach one.

## Split and training
Chronological, last 90 days per user for test. Each test row uses data at least 30 days older than itself;
parameters are fitted before the test window. Features and model settings were compared on the last 90 days of
training. One pooled model for all users (`user_id` is not an input). After scoring, the model is refitted on all
labelled history. `RandomForestRegressor` handles non-linear interactions; Ridge is the linear benchmark. XGBoost and histogram
gradient boosting performed almost identically (`scripts/compare_extra_models.py`).
The squared-error criterion is deliberate: the absolute-error criterion gave lower daily MAE on validation but a bias of about
−46 USD per day, which distorts the summed balance.

## Results (test 2025-10-02 → 2025-12-30, 40 users, 3,600 rows)
| Approach | MAE | RMSE | R² | Relative score | MAE change vs best baseline |
|---|---:|---:|---:|---:|---:|
| Random Forest | 123.2 | 180.5 | 0.82 | 38.3 | **6.3% better** |
| day-of-month mean (extra) | 131.5 | 192.9 | 0.80 | 34.2 | best baseline |
| Ridge | 132.4 | 191.7 | 0.80 | 33.8 | 0.7% worse |
| moving average | 186.8 | 429.8 | −0.01 | 6.5 | 42.1% worse |
| schedule only (reference) | 199.8 | 434.5 | −0.03 | 0 | 52.0% worse |
| naive 30-day lag | 211.3 | 410.1 | 0.08 | 0 | 60.8% worse |
| weekday mean | 212.8 | 442.6 | −0.07 | 0 | 61.9% worse |

Against the best *required* baseline (moving average) the MAE improvement is 34.0%.

Read these with the following:
- **The schedule is missing half of payroll.** It lists pay on the 15th; the transactions also pay on the 28th.
  That pay is therefore "variable", and it explains most of the 34% gain. Excluding day 28, MAE is 121.0
  (model), 124.7 (moving average) and 129.2 (day-of-month mean).
- Median absolute error is worse for the model (107.7) than for the moving average (81.3).
- Mean absolute error of a 30-day cumulative total: model 819 USD, day-of-month 880, moving average 1,064.
  Over 90 days, the naive and moving-average baselines have lower cumulative error than the model.

Every training run rewrites `artifacts/metadata/forecast_metrics.json`, `feature_schema.json`,
`training_metadata.json` and `artifacts/models/forecast_model.joblib`, and warns if the selected model does not
beat the strongest baseline. Print the table with `make evaluate`.

## Limitations
- Synthetic data; no claim about real-world accuracy. One test window (Oct–Dec).
- **Transfers are excluded** because they net to about zero across a user's own accounts. In this dataset,
  checking only has `transfer_out` (about 130 USD per user per month), so the projected *checking* balance is
  optimistic by about that on average.
- The inflow/outflow split comes from a daily net prediction, so same-day variable inflows and outflows are
  netted. Gross totals are likely understated.
- One-off large expenses are not predictable from lagged data. No uncertainty interval yet.
- The forecast starts the day after the last transaction date in the data, not on today's date.
- The maximum horizon is 30 days, equal to the feature lag.
- 30 of 40 synthetic users have a negative current balance, which drives many high-risk results in Stage 4.

**Next step:** add the day-28 payroll to the schedule source, retrain, and re-compare with the baselines.
