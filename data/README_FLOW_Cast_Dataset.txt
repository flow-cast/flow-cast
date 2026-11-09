# FLOW_Cast Synthetic Financial Dataset

All records in this package are synthetic and were generated for educational/research prototyping. They do not describe real people or real bank accounts.

## Files
- `flow_cast_transactions.csv`: transaction-level records for categorization, spending analytics, and anomaly-detection experiments.
- `flow_cast_daily_forecasting.csv`: complete daily user-level panel for time-series forecasting and cash-flow risk analysis.
- `flow_cast_user_profiles.csv`: synthetic user/account profile data, opening balances, monthly income, rent, and minimum reserve.
- `flow_cast_income_bill_schedule.csv`: expected income and rent schedule, suitable as supporting input to a cash-flow risk engine.

## Coverage
- 40 synthetic users; checking and savings account identifiers.
- Dates from 2024-01-01 through 2025-12-30 (730 days).
- USD only.
- Transaction records include merchant/description, category, transaction type, amount, completion status, recurring flag, balance after transaction, and anomaly labels.
- A small share of variable spending transactions has injected unusual-amount anomalies. These labels are synthetic and intended for pipeline testing, not real-world fraud claims.
- Daily forecasting file contains total expenses, total income, refunds, transaction counts, inflows/outflows, closing balance, rolling average expenses, projected 30-day balance, reserve, and a derived risk label.

## Important methodology notes
1. For forecasting, split chronologically within each user. Do not randomly split rows across time.
2. Fit preprocessing/feature scaling on training data only.
3. `is_anomaly` is a synthetic ground-truth label. Use it to evaluate detection, but do not include it as a model input.
4. `risk_flag` and `risk_level` are rule-derived labels. Do not use columns that directly encode the target (such as `projected_balance_30d` if predicting `risk_flag`) as model inputs, or the evaluation will leak the answer.
5. Transfers are not income or spending. Exclude `transfer_in` and `transfer_out` from expense/income totals, while tracking them separately for account balances.
6. Refunds are represented as positive amounts and should be counted as cash inflows, but they are not salary income.
7. This is a synthetic starter dataset. For a research report, clearly disclose that the data are simulated and avoid claiming real-world validity without external validation.
