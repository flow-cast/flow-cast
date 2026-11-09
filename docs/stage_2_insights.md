# Stage 2 — Insights: what patterns exist?

| Module | Method |
|---|---|
| `spending_trends` | Monthly income/spending with month-over-month % change; weekly/daily/category trends |
| `period_comparison` | Latest complete month vs previous, per category (partial last month ignored) |
| `recurring_payments` | Same description+category, ≥3 occurrences, weekly/monthly gap, stable amount |
| `anomaly_detection` | Robust z-score (median/MAD) per category; threshold in `insights_config.yaml` |
| `income_spending_analysis` | Income, spending, net, savings rate |
| `insight_generator` | Sentences, each backed by a computed number |

Median/MAD is used instead of mean/std because the anomalies we look for would inflate a standard deviation and hide themselves.
