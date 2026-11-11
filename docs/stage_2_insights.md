# Stage 2 — Insights: what patterns exist?

> All data is synthetic (educational/research prototyping). Every API response carries a disclaimer.

## Flow

```
full user history ──► metrics ──► Insight objects (numbers in `evidence`) ──► wording ──► API
        ▲                                      │
 Stage 1 period ── display period ─────────────┘  (totals, top category, reserve days, anomaly list)
```

**Analysis history vs display period.** Stage 1 may be filtered to a dashboard period
(e.g. last 30 days). Recurring payments, anomaly baselines and month-over-month trends need
more history than that (U001, last 30 days: 0 recurring / 0 anomalies; full history: 8 / 4),
so `InsightsService.run(categorized, history=all_transactions, minimum_reserve=...)` rebuilds
the user's full history with Stage 1's own rules (one user, checking only, flow classes) and
cuts it at the display period's end, so no future data is used. Stage 1 code is unchanged.

## Modules (`src/flow_cast/stages/stage_2_insights/`)

| Module | Method |
|---|---|
| `spending_trends` | Monthly income/spending, weekly/daily/category trends, 7/14/30-day rolling means |
| `period_comparison` | Latest **complete** month vs previous per category with a materiality rule; 30/60/90-day current vs previous windows |
| `recurring_payments` | Same merchant + category, ≥3 occurrences, weekly/biweekly/monthly median gap, **gap std ≤ 3 days**, amount CV ≤ 0.5 |
| `anomaly_detection` | Robust z-score (median/MAD) per category with recurring bills excluded; threshold 3.5 |
| `income_spending_analysis` | Income, spending, net, savings rate (display period) |
| `reserve_pressure` | Days at/below `minimum_reserve`, longest streak, lowest balance, shortfall |
| `insight_generator` | One builder per insight type → `Insight` (type, severity, headline, evidence, why_it_matters, action, impact); ranking |
| `phrasing` | 2–4 phrasing variants per insight, seeded by `(user_id, key, seed)`; no repeats on one screen |
| `rephrase` | Optional LLM rewording (off by default), with number/date checks and template fallback |
| `evaluation` | Precision/recall/F1/confusion matrix vs `is_recurring` / `is_anomaly`, per-category, threshold sweep, output checks |
| `service` | Orchestration |

## Rules that came from checking the data

- **Month-over-month noise.** Variable categories are random draws. A change is reported only if
  |Δ$| ≥ $100 **and** (|Δ%| ≥ 25% or new) **and** |Δ$| > 1.5 × the user's median past swing; max 3 per user.
  U001 went from 12 reported changes to 5 material ones (3 shown).
- **Partial month.** Data ends 2025-12-30, so December is dropped and Oct vs Nov is compared; months are named in every sentence.
- **Zero previous month** → "new this month", `change_pct` stays null (never NaN/∞ in JSON).
- **Rent is fixed.** If the top category is a fixed cost, the headline leads with the biggest flexible category.
  Travel is never described as "trips".
- **Income** is taken from transactions (paid on the 15th and 28th); the schedule file holds only the 15th.
- **`projected_balance_30d`** double-counts bills and is not used.
- **Daily balance.** Derived from checking-account `balance_after_transaction` in timestamp order. The daily file's
  `closing_balance` agrees on 96% of user-days; all 1,077 mismatches are on or carried forward from transfer days,
  where it holds the *savings* balance.
- Ground-truth flags are used **only** for evaluation, never as detector inputs. Results are called "unusual", never "fraud".

## Evaluation (all 40 users, `python scripts/evaluate_insights.py`)

| Detector | Accuracy | Precision | Recall | F1 | Before |
|---|---|---|---|---|---|
| Recurring | 1.000 | 1.000 | 1.000 | 1.000 | found 4 of 8 bills per user |
| Anomaly (z > 3.5) | 0.999 | 1.000 | 0.763 | 0.866 | z > 6: recall 0.611 |

Anomaly threshold sweep: 3.0 → P 1.00 / R 0.80; 3.5 → 1.00 / 0.76; 4.0 → 1.00 / 0.74; 6.0 → 1.00 / 0.61.
3.5 was chosen over the best-F1 3.0 to keep a margin, because thresholds were tuned on the same data (numbers are optimistic).
Eight percent of labelled anomalies have z < 1 (their amount looks normal), so no amount-based rule can find them.

## Ranking and wording

Severity (`alert` > `watch` > `info`), then dollar `impact`. The top 5 headlines go to `insights` / `cards`, the rest to `more`.
Templates lead with dollars, then %, round to whole dollars, say "about" for estimates and name the comparison basis.
Wording seed: `wording.seed` in `configs/insights_config.yaml` (null = today's date → stable within a day).

Optional LLM rephrase (`wording.llm_rephrase: true`, needs `pip install anthropic` and credentials): only the finished
sentence is sent, merchant names are masked, and the reply is accepted only if every number and month is unchanged.

## EDA and tests

- `notebooks/stage_2_insights/04_insights_eda.ipynb`: dataset checks, distributions, trends, 30/60/90 comparison,
  Mann-Whitney test, recurring and anomaly feature plots, evaluation, reserve chart, validation of all users.
  Figures in `reports/figures/stage_2_insights/`.
- `tests/unit/test_insights.py`: isolation, zero previous month, partial month, materiality, variable recurring bills,
  anomalies, 30/60/90 boundaries, transfers/refunds, reserve (equal/below/none), duplicates, deterministic wording,
  ranking, LLM fallback, API.
