# Stage 3 — 30-day cashflow forecast

**Target.** Predict daily *variable* net cashflow = actual net − scheduled net (scheduled income − scheduled bills).
The final forecast is `scheduled_net + predicted_variable`. Scheduled payroll/rent come only from the schedule, so they
cannot be double counted. Items past the schedule's end are projected monthly (`scheduled_cashflow.py`).

**No leakage.** Every rolling/lag feature for day *t* is shifted by `feature_lag_days` (30) before rolling, so it uses
only data ≤ *t*−30. That is what is knowable when forecasting 30 days ahead, so one feature function serves training
and every day of the inference horizon. Weekday means are lagged by 5 weeks (35 days ≥ 30).

**Split.** Chronological per user: last 90 days = test. Warm-up rows without lagged features are dropped for all models.

**Baselines (built first).** naive (value 30 days ago), moving average (trailing 30-day mean), weekday mean — all from
the same lagged information, plus the same scheduled component, scored on the same rows.

**Model.** `HistGradientBoostingRegressor` (config: `model_config.yaml`). Candidates are compared with the baselines;
`train.py` warns if the selected model does not beat the best baseline. Latest run (test window 2025-10-02 → 2025-12-30):

| model | MAE | RMSE |
|---|---|---|
| hist_gradient_boosting | 122.5 | 179.3 |
| baseline: moving_average | 186.8 | 429.8 |
| ridge | 192.3 | 373.5 |
| baseline: naive | 211.3 | 410.1 |

Metrics are rewritten by every training run (`artifacts/metadata/forecast_metrics.json`).

**Balance projection.** `balance[t] = balance[t−1] + net[t]`, starting from the latest checking balance.
Daily inflow/outflow = scheduled items + the sign-split of the predicted variable component.
**Known limit:** transfers are excluded from the forecast, as they net to ~0 across the user's own accounts.
