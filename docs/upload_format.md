# Testing the model on a new user: transaction CSV format

Upload one person's checking-account transactions as a CSV. FLOW_Cast forecasts their next
1–30 days with the **already trained** Random Forest. Nothing is retrained and nothing is
written to disk. By default it also runs a **backtest**: it hides the last 30 days, forecasts them
from the earlier data, and scores the forecast against what really happened.

## 1. The format

### Required columns

| Column | What it holds | Example |
|---|---|---|
| `date` | Date of the transaction | `2026-03-14` or `03/14/2026` |
| `description` | Merchant or bank description | `OAKWOOD APTS RENT` |
| `amount` | **Negative = money out**, positive = money in | `-1325.00`, `1985.40` |
| `balance` | Checking balance **after** this transaction | `2860.40` |

`balance` can be left out **only if** you send `current_balance` (today's balance) with the
upload. The past balances are then rebuilt from the amounts.

### Optional columns (used when present)

| Column | Values | If missing |
|---|---|---|
| `transaction_type` | `expense`, `income`, `refund`, `transfer_in`, `transfer_out` (also `debit`/`credit`, `deposit`, `withdrawal`, …) | inferred from the amount's sign; descriptions containing "refund" or "transfer" are recognised |
| `category` | e.g. `Groceries`, `Dining`, `Housing`, `Utilities` | keyword rules from `configs/categorization_config.yaml`; unmatched spending → `Other` |
| `merchant` | clean merchant name | `description` is used |
| `status` | `completed`/`posted`/`cleared` are kept; `pending` rows are dropped | all rows count as completed |
| `account_id` | one account; if you have several, mark checking with an id ending in `CHK` | all rows are one checking account |
| `user_id` | only if the file holds several people (then also send `user_id`) | `NEW_USER` |
| `transaction_id` | unique id | generated |

When `transaction_type` is given, the sign of `amount` is ignored, as in the training data.

### Header names are flexible
Case and spaces don't matter. These are also recognised: `Posted Date`, `Posting Date`,
`Transaction Date` (date); `Memo`, `Details`, `Name` (description); `Payee` (merchant); `Type`
(transaction_type); `Running Balance`, `Closing Balance` (balance). Instead of `amount`, you can
send two columns, `Debit` and `Credit` (also `Withdrawal`/`Deposit`, `Money Out`/`Money In`).
Amounts like `$1,234.50`, `(45.00)` and `45.00-` are understood. Rows can be newest-first or
oldest-first.

### Data requirements

- **At least 120 days** of history to get a forecast (the model's features look 30–90 days back).
- **At least 150 days** for the backtest (120 to forecast from + 30 to check against).
- More history is better: 6–12 months gives the day-of-month features (the model's strongest
  input) several months to learn from.
- One person, one checking account, no gaps of missing months.
- Under 10 MB. At most 20% of rows may have an unreadable date or amount; those rows are dropped
  and reported.

### Minimal example (`data/sample/upload_template.csv`)

```csv
date,description,amount,balance
2026-01-01,OAKWOOD APTS RENT,-1325.00,1075.00
2026-01-02,ACME LOGISTICS PAYROLL,1985.40,3060.40
2026-01-02,TRANSFER TO SAVINGS,-200.00,2860.40
2026-01-03,CORNER CAFE,-12.75,2847.65
2026-01-05,CITY POWER & LIGHT,-91.20,2756.45
2026-01-06,ONLINE MARKETPLACE REFUND,24.99,2781.44
```

A full 11-month example of a user who is **not** in the training data:
`data/sample/new_user_bank_export.csv` (made up, regenerate with
`python scripts/make_example_upload.py`). Files in the training format
(`data/raw/flow_cast_transactions.csv` columns) are accepted as they are.

## 2. How to run it

Start the API (from the project root, with the virtual environment active):

```bash
make api            # = uvicorn flow_cast.api.main:app --reload
```

**Browser:** open <http://localhost:8000/docs>, then **upload → POST /api/v1/upload/forecast →
Try it out**. Choose your file and press **Execute**.

**curl:**

```bash
curl -X POST http://localhost:8000/api/v1/upload/forecast \
  -F "file=@data/sample/new_user_bank_export.csv" \
  -F "minimum_reserve=1500"
```

**Without the server:**

```bash
python scripts/forecast_from_csv.py data/sample/new_user_bank_export.csv --minimum-reserve 1500
python scripts/forecast_from_csv.py my_bank.csv --current-balance 2450.10 --daily
```

### Optional form fields

| Field | Default | Meaning |
|---|---|---|
| `forecast_days` | 30 | 1–30 |
| `current_balance` | last `balance` in the file | today's checking balance; required if there is no balance column |
| `minimum_reserve` | 1000 (`configs/risk_config.yaml`) | the cushion the risk stage protects |
| `monthly_income`, `monthly_rent` | averages from the file | model features; override if the file is unrepresentative |
| `user_id` | – | only for files with several users |
| `backtest` | true | run the holdout check |

## 3. What happens to the file

1. **Standardize** (`src/flow_cast/data/upload_adapter.py`): map headers, parse dates and
   amounts, infer types and categories, order rows in time and rebuild balances if needed.
2. **Schedule** (`src/flow_cast/pipeline/upload_pipeline.py`): as in training, only *recurring
   income* and *rent/mortgage* count as known future cashflow. Weekly and biweekly pay continues
   every 7/14 days; monthly items (including pay on fixed days such as the 15th and 28th) continue
   on their usual day. Everything else is "variable" cashflow, which the model predicts.
3. **Profile:** `monthly_income`, `monthly_rent` (model features) and `minimum_reserve`.
4. **Stages 1–4:** categorization, insights, the 30-day forecast with the trained model, and risk.
5. **Backtest:** steps 1–4 are repeated on the data up to *end − 30 days* only (the schedule and
   profile are rebuilt from that data, so nothing leaks). The forecast is then compared with the real
   following 30 days.

## 4. Reading the response

| Part | Contents |
|---|---|
| `upload` | rows received, used and dropped (with reasons), mapped columns, date range, **`inferred`** (everything the file did not contain), warnings |
| `profile_used`, `assumptions` | the income, rent, reserve and balance the model was given, and where each came from |
| `schedule_detected` | recurring pay and rent: cadence, typical amount, next expected date |
| `forecast` | same shape as `GET /forecast/{user_id}` (see `docs/api_contract.md`) |
| `risk` | same shape as `GET /risk/{user_id}` |
| `spending_summary`, `top_categories`, `key_insights` | Stages 1–2 |
| `backtest` | `daily_net_cashflow` MAE/RMSE/total error for the **model** and two baselines; `beats_schedule_only`, `beats_average_last_30_days`; `relative_score_vs_schedule_only`; `balance` (predicted vs actual ending and minimum); a `daily` table |

**How to judge the model:** use the backtest. If it **beats `schedule_only`** (known pay and rent,
nothing else), it adds information. If it beats `average_last_30_days`, it is better than a simple
average. `total_error` < 0 means it predicted more spending than happened. The relative score is
not an accuracy percentage.

## 5. Known limits (read before drawing conclusions)

- **The model was trained on 40 synthetic users whose daily spending is very similar
  ($148–$202/day).** A Random Forest cannot predict outside the range it was trained on. For
  someone who spends much less or much more, it pulls the forecast towards that range. The
  bundled example user spends about $60/day. In its backtest the model predicted about $85/day
  more spending than happened and lost to the schedule-only baseline (MAE $94 vs $54). A training
  user re-uploaded in bank-export format (U007) beat both baselines. This gap is what this
  feature is meant to reveal; fixing it needs more varied training data, or a target scaled to
  each user's own spending.
- Pay that is neither weekly, biweekly nor on fixed days of the month (e.g. gig income) is not
  scheduled; the model treats it as variable.
- Monthly projection uses the last amount and the usual day; a raise or a moved rent date shows
  up only after it has happened at least once.
- Transfers between your own accounts are excluded from cashflow (as in training), so the
  projected balance assumes no such transfers.
- Results describe this file only. One user's backtest is a single 30-day sample, not a model
  evaluation.
