# Stage 4 — Risk status

**Question:** over the forecast horizon, will the user's projected balance stay at or above the minimum reserve they
want to keep — and if not, when, how deep, for how long, and does it recover?

Stage 4 evaluates the **whole projected balance path**, not the ending balance: a dip below reserve on day 10 counts
even if the balance recovers by day 30.

## Where it sits

```
Stage 3 ForecastResult.daily ──┐
user_profiles.minimum_reserve ─┼─> RiskService.run ─> RiskResult ─> /api/v1/risk/{user_id}, /api/v1/overview/{user_id}
cleaned income/bill schedule ──┘   (optional: names the real bill behind a shortfall)
```

`StagePipeline.run` calls `stage4.run(ctx.forecast, ctx.minimum_reserve, schedule=schedule, user_id=ctx.user_id)`.
Stage 4 never re-forecasts and never modifies Stages 1–3.

| Input | Source | Required |
|---|---|---|
| `date`, `projected_balance` per day | `ForecastResult.daily` (Stage 3) | yes |
| `forecasted_net_cashflow` | `ForecastResult.daily` | only for `volatility_basis: net_cashflow` |
| `scheduled_outflow`, `scheduled_inflow` | `ForecastResult.daily` | no — used to cite bills / income |
| `current_balance`, `summary.horizon_days` | `ForecastResult` | no — "already below reserve" wording; horizon cross-check |
| `minimum_reserve` | `user_profiles` (via `InferencePipeline.profile`) | yes (see reserve policy) |
| schedule (`description`, dates, amounts) | cleaned schedule, projected with Stage 3's `project_schedule` | no |

## Modules (`src/flow_cast/stages/stage_4_risk/`)

| Module | Responsibility |
|---|---|
| `config.py` | load + validate `configs/risk_config.yaml` (raises `ConfigError`) |
| `input_validation.py` | validate / prepare the Stage 3 forecast |
| `reserve_checker.py` | resolve and validate the reserve |
| `breach_detection.py` | breach periods, days below, recovery, negative balance |
| `risk_scoring.py` | the four components, weighted score, per-component breakdown |
| `thresholds.py` | status from score; negative-balance override (`classify`) |
| `obligations.py` | the real scheduled bill behind a shortfall |
| `explanations.py`, `recommendations.py` | text built only from computed values |
| `service.py` | `RiskService` orchestration + logging |
| `schemas.py` | `RiskResult`, `RiskComponent`, `BreachPeriod`, `ScheduledObligation` |
| `evaluation.py`, `charts.py` | evaluation helpers and figures (not used at inference) |

## Scoring methodology

```
score = 100 × ( w_shortfall · depth + w_duration · days_below / horizon + w_proximity · closeness + w_volatility · σ / reserve )
```

Each term is clipped to [0, 1]; weights are validated to be non-negative and sum to 1, so the score is in [0, 100].
"reserve" in denominators is `max(reserve, reserve_normalization_floor)`.

| Component | Definition | Default weight |
|---|---|---|
| depth | deepest shortfall below reserve ÷ reserve (0 if never below) | 0.40 |
| duration | total days below reserve ÷ horizon (days, not number of periods) | 0.25 |
| closeness | `1 − headroom / (proximity_headroom_multiple × reserve)`; headroom = how far the **lowest** projected balance stays above reserve (0 if it breaches). Breach → 1; lowest point ≥ one reserve above → 0 | 0.20 |
| σ / reserve | population std (ddof=0) of the daily **projected balance** path ÷ reserve; one-day horizon → 0 | 0.15 |

**Worked example** (reserve $1,000; balances 1500, 1200, 700, 850, 1100, 1300, 1500 × 4 over 10 days):
depth 0.3, duration 0.2, closeness 1, σ = 282.89 → 0.2829;
score = 100 × (0.12 + 0.05 + 0.20 + 0.0424) = **41.2 → MEDIUM**. Its ending balance alone ($1,500) would look safe.

### Classification

Thresholds are inclusive lower bounds checked from CRITICAL down (`score ≥ 75` CRITICAL, `≥ 50` HIGH, `≥ 25` MEDIUM,
else LOW). The status is read from the published score (rounded to `score_decimals`), so they always agree; a score of
exactly 50.0 is HIGH.

### Negative-balance override

If **any** projected balance is `< 0` (and `critical_if_balance_negative: true`), the status is at least CRITICAL —
even if the path recovers and ends positive. The override changes the **status only**: `score` stays the weighted
formula (so it always equals the sum of `components[*].contribution`), `score_status` shows the status the score alone
gives, and `negative_balance_override_applied` says whether the rule raised it.

### Boundary conventions

- Breach: `projected_balance < reserve` (a balance exactly at the reserve keeps it).
- Negative: `projected_balance < 0`.
- Recovery date: first day back at/above the reserve after a breach period; `recovery_expected` is true when the path
  ends at/above the reserve after breaching. Recovery on the final day counts.

## Configuration (`configs/risk_config.yaml`)

| Key | Meaning |
|---|---|
| `scoring_weights` | the four weights (must sum to 1) |
| `status_thresholds` | LOW (must be 0) < MEDIUM < HIGH < CRITICAL ≤ 100 |
| `critical_if_balance_negative` | the override rule |
| `proximity_headroom_multiple` | headroom (in reserves) at which closeness reaches 0 |
| `default_minimum_reserve` | used only when the profile has no reserve, with a warning; `null` makes that an error |
| `volatility_basis` | `projected_balance` (specification, default) or `net_cashflow` (pre-v0.2 behaviour) |
| `reserve_normalization_floor` | lower bound on the reserve used as a denominator |
| `score_decimals` | rounding of the published score |

Invalid values (missing keys, wrong types, weights not summing to 1, unordered thresholds…) raise `ConfigError` when
`RiskService` is created. Tuning needs no code change.

## Validation policy

Errors (`DataValidationError`, HTTP 422): no / empty forecast, missing `date` or `projected_balance`, unparseable
dates, missing / non-numeric / NaN / infinite balances, duplicate dates, gaps between days, horizon ≠ summary
`horizon_days`, profile user ≠ forecast user, negative / non-numeric / infinite reserve.
Preprocessing (reported in `warnings`): unsorted rows are sorted. Missing balances are **never** filled (a 0 would
invent a negative-balance risk).

Reserve policy: missing → configured default + warning (`reserve_source: "config_default"`); zero → allowed, only a
negative balance breaches, reserve-relative terms use the floor, warning added.

## Explanations and recommendations

Generated from computed values only, covering: no breach; temporary breach (date, depth, recovery date); persistent
breach (no recovery before the horizon end); balance already below the reserve today; negative balance and the
override; multiple breach periods (each listed); the largest real scheduled bill due on or before the first breach (or
the lowest point). A bill is named only from the schedule; without one, only Stage 3's `scheduled_outflow` amount is
cited; with neither, no bill is mentioned. Income is cited as the recovery reason only when scheduled income lands on
the recovery date. Recommendations are options, never guarantees, and never suggest cancelling a specific payment.

## Output (`GET /api/v1/risk/{user_id}`)

The v0.1 fields are unchanged; the rest were added. Illustrative response (real values for synthetic user U026 with
the baseline forecast):

```json
{
  "user_id": "U026", "status": "HIGH", "score": 58.2, "required_reserve": 750.0,
  "minimum_projected_balance": 378.07, "minimum_balance_date": "2026-01-14",
  "reserve_breached": true, "breach_days": 4, "first_breach_date": "2026-01-11", "max_shortfall": 371.93,
  "explanation": "Risk is high because the projected balance falls below the required reserve of $750 on 2026-01-11. ...",
  "recommendations": ["Reduce or delay about $372 of spending before 2026-01-11, ...", "..."],
  "forecast_horizon_days": 30, "score_status": "HIGH",
  "negative_balance": false, "first_negative_date": null, "negative_balance_override_applied": false,
  "recovery_expected": true, "recovery_date": "2026-01-15",
  "breach_periods": [{"start_date": "2026-01-11", "end_date": "2026-01-14", "days": 4,
                      "lowest_balance": 378.07, "max_shortfall": 371.93, "recovery_date": "2026-01-15"}],
  "components": {"shortfall": {"value": 0.4959, "weight": 0.4, "contribution": 19.84},
                 "duration": {"value": 0.1333, "weight": 0.25, "contribution": 3.33},
                 "proximity": {"value": 1.0, "weight": 0.2, "contribution": 20.0},
                 "volatility": {"value": 1.0, "weight": 0.15, "contribution": 15.0}},
  "upcoming_obligation": {"date": "2026-01-01", "amount": 1450.0, "description": "Rent Payment"},
  "reserve_source": "profile", "warnings": []
}
```

Money is in the profile currency (all USD), rounded to cents; dates are `YYYY-MM-DD`. `/overview` keeps its existing
`risk` block (status, score, reserve_breached, explanation, recommendations).

## Running

```bash
make pipeline                     # all four stages for U001 (prints the risk block)
python scripts/evaluate_risk.py   # -> reports/model_evaluation/risk_evaluation.json, reports/figures/stage_4_risk/
pytest tests/unit/test_risk.py    # Stage 4 tests (pytest tests for everything)
```

Notebooks: `notebooks/stage_4_risk/01_risk_analysis.ipynb` (EDA, balance-vs-reserve charts),
`02_risk_threshold_analysis.ipynb` (methodology, thresholds, weight sensitivity),
`03_risk_evaluation.ipynb` (scenarios A–F, property checks, historical backtest). The evaluation uses the saved Stage 3
model if trained, otherwise fits the configured model in memory (nothing is saved).

## Why a formula, not a classifier

The score is specified as a configured formula; it is deterministic, auditable term by term, and tunable through
config. There are no real outcome labels (the dataset's `risk_level` is itself rule-derived), so a trained classifier
would only learn to imitate a rule. Evaluation therefore checks properties: each driver raises the score, the score is
in [0, 100], thresholds and override are exact, breach days equal the sum of periods, contributions sum to the score —
plus weight sensitivity and a backtest on actual 30-day checking-balance windows. All checks pass
(`reports/model_evaluation/risk_evaluation.json`).

## Findings on the project data

- 30 of 40 users start the forecast with a negative checking balance (below their reserve), so they
  breach from day 1 and are CRITICAL. This is a property of the synthetic data.
- With the in-memory Random Forest: 7 LOW, 1 HIGH, 32 CRITICAL. The volatility basis (balance vs. net cashflow) does
  not change any user's status.
- Historical backtest (960 real 30-day windows): 76% contain a breach, 71% a negative balance; 11% of breached windows
  recover within the window.

## Limitations and future work

- Closeness is measured in money (headroom at the lowest point), not in time until the first breach (existing config
  definition). A time-to-breach term could be added as a separate configured component.
- Stage 3 gives a point forecast; σ is the variability of the projected path, not forecast uncertainty. Prediction
  intervals from Stage 3 would allow "probability of breach".
- Thresholds and weights are not validated against real overdraft outcomes; with such labels they could be calibrated.
- The volatility term saturates at 1 when normal balance swings exceed the reserve, so it adds a near-constant 15 points
  for many users.
- Single currency; Stage 3 output carries no currency field.
