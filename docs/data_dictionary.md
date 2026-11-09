# Data dictionary (all synthetic; see `data/README_FLOW_Cast_Dataset.txt`)

## flow_cast_transactions.csv
`transaction_id, user_id, account_id (A001-CHK / -SAV), transaction_date, transaction_timestamp, description,
merchant, category, transaction_type (expense | income | refund | transfer_in | transfer_out), amount (positive),
currency, status, balance_after_transaction, is_recurring, is_anomaly, anomaly_type, source`.
`is_anomaly` is a ground-truth label: use for evaluation only, never as a model input.

## flow_cast_user_profiles.csv
`user_id, checking_account_id, savings_account_id, opening_checking_balance, monthly_income, monthly_rent,
minimum_reserve, currency`. `minimum_reserve` is the reserve Stage 4 checks against.

## flow_cast_income_bill_schedule.csv
`schedule_id, user_id, account_id, schedule_type (expected_income | upcoming_bill), description, scheduled_date,
expected_amount, currency, is_active`. Covers payroll and rent through 2025-12-15; later dates are projected monthly.

## flow_cast_daily_forecasting.csv
Daily user panel: totals, `cash_inflows/outflows`, `closing_balance`, rolling features and rule-derived
`risk_flag/risk_level`. `projected_balance_30d` and the risk labels encode the target: never use as model inputs.
The production pipeline derives cashflow from transactions (transfers excluded) rather than these columns.
