# API contract (`/api/v1`)

| Method & path | Returns |
|---|---|
| `GET /health` | `{status}` |
| `GET /users`, `GET /users/{user_id}` | user ids / profile |
| `POST /upload/transactions` | validates a CSV in the exact training schema, stages it in `data/interim/`; returns rows, users, warnings |
| `POST /upload/forecast` | multipart: `file` (any bank-style CSV) + optional `forecast_days`, `current_balance`, `minimum_reserve`, `monthly_income`, `monthly_rent`, `user_id`, `backtest`. Forecasts a NEW user with the trained model (no retraining, nothing saved): `upload` report, `profile_used`, `assumptions`, `schedule_detected`, `forecast` and `risk` (shapes below), insights, and a 30-day holdout `backtest`. Format and limits: `docs/upload_format.md` |
| `GET /categorization/{user_id}` | summary totals + category spending |
| `GET /insights/{user_id}[?days=N]` | top insight sentences + ranked `cards` / `more` (headline, severity, evidence, why_it_matters, action), trend, recurring, anomalies, category changes, 30/60/90-day comparisons, reserve pressure, `analysis_period` vs `display_period`, disclaimer. `days` limits the shown period; detection still uses full history |
| `POST /forecast` | body `{"user_id", "forecast_days": 1-30 (default 30)}` → forecast (below) |
| `GET /forecast/{user_id}[?forecast_days=N]` | same forecast |
| `GET /forecast/metrics` | metrics of the last training run (development / monitoring; restrict in production if needed) |
| `GET /risk/{user_id}` | status, score, reserve breach details, explanation, recommendations, score components, breach periods, recovery, negative-balance override, scheduled bill, warnings (see `docs/stage_4_risk.md`) |
| `GET /overview/{user_id}` | dashboard bundle of the above |

Errors: `{"error": "<ExceptionName>", "detail": "..."}` — 404 unknown user, 422 invalid data, 500 other.
Interactive docs at `/docs` when the server runs (`make api`).

## Forecast response
```json
{
  "user_id": "U002", "forecast_horizon_days": 30, "current_balance": 28654.55,
  "model": {"name": "RandomForestRegressor", "target": "variable_net_cashflow",
            "trained_at": "<ISO time>", "data_through": "2025-12-30"},
  "summary": {"horizon_days", "current_balance", "total_inflow", "total_outflow", "expected_outflow",
              "net_cashflow", "minimum_projected_balance", "minimum_balance_date", "ending_projected_balance"},
  "daily_forecast": [{"date", "scheduled_inflow", "scheduled_outflow", "predicted_variable_net",
                      "forecasted_inflow", "forecasted_outflow", "expected_outflow",
                      "forecasted_net_cashflow", "projected_balance"}]
}
```
(`summary` and `daily_forecast` list field names.) `expected_outflow` is scheduled spending only;
`forecasted_outflow` also includes the predicted variable outflow. `/overview` embeds the same `summary`.

Forecast errors: **400** malformed request or horizon outside 1–30 · **404** unknown user, or no history or balance ·
**422** invalid data or fewer than 120 days of history · **500** missing model, feature-schema mismatch or inference
failure. The forecast endpoints never substitute a baseline. `/overview` and `/risk` fall back to a baseline when no
model is available, and report it as `model_used: "baseline:..."` in the pipeline.
Restart the server after retraining; the model is loaded once.

## Risk response
```json
{
  "user_id", "status", "score", "required_reserve", "minimum_projected_balance", "minimum_balance_date",
  "reserve_breached", "breach_days", "first_breach_date", "max_shortfall", "explanation", "recommendations",
  "forecast_horizon_days", "score_status", "negative_balance", "first_negative_date",
  "negative_balance_override_applied", "recovery_expected", "recovery_date",
  "breach_periods": [{"start_date", "end_date", "days", "lowest_balance", "max_shortfall", "recovery_date"}],
  "components": {"shortfall|duration|proximity|volatility": {"value", "weight", "contribution"}},
  "upcoming_obligation": {"date", "amount", "description"} | null,
  "reserve_source": "profile" | "config_default", "warnings": []
}
```
The first twelve fields are the original contract. `score` = sum of `components[*].contribution`; `status` can be
higher than `score_status` only through the negative-balance override. Invalid forecast or reserve data → **422**.
