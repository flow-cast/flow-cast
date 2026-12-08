# FLOW_Cast — Financial Analysis & Cashflow Forecasting

FLOW_Cast is a machine-learning project that helps users understand spending, discover financial patterns, forecast upcoming cashflow, and assess whether their projected balance can maintain a minimum cash reserve.

## Workflow overview

The application has four connected stages:

1. **Categorization** — Where is the money going?
2. **Insights** — What patterns or unusual behavior can be identified?
3. **Cashflow Forecast** — What are the expected inflows, outflows, and future balance?
4. **Risk Status** — Is the projected balance sufficient to maintain the minimum reserve?

> **Dataset note:** The supplied dataset is synthetic and intended for educational/research prototyping. It does not describe real people or real bank accounts. Disclose this when presenting results; do not claim real-world validity without external validation.

## Workflow diagram

```mermaid
flowchart TD
    A["Input: Select 1 of 40 users<br/>or upload a transaction CSV"] --> B["Validate & prepare data<br/>Schema, dates, amounts, status, user ID"]
    B --> C["Stage 1: Categorization<br/>Category totals, percentages, pie chart"]
    C --> D["Stage 2: Insights<br/>EDA, trends, recurring expenses, anomalies"]
    D --> E["Stage 3: Cashflow Forecast<br/>Inflows, outflows, net cashflow, projected balance"]
    E --> F["Stage 4: Risk Status<br/>Compare projected daily balance to reserve"]
    F --> G["Final Dashboard<br/>Spending + insights + forecast + risk explanation"]
```

The stages should share the selected user and analysis period, while remaining separate, testable modules.

## Dashboard wireframe

The figures below are illustrative placeholders, not actual results for a particular user.

```text
┌──────────────────────────────────────────────────────────────────┐
│ FLOW_Cast — Financial Overview                                    │
│ User: [Select user ▼]  Period: [Last 30 days ▼]  [Upload CSV]     │
├──────────────────────────────────────────────────────────────────┤
│ 1. CATEGORIZATION                                                 │
│ ┌────────────────────────┐ ┌───────────────────────────────────┐ │
│ │ Spending by category   │ │ Total expenses: $2,450             │ │
│ │      (Pie Chart)       │ │ Top category: Housing              │ │
│ │                        │ │ Category totals and percentages    │ │
│ └────────────────────────┘ └───────────────────────────────────┘ │
├──────────────────────────────────────────────────────────────────┤
│ 2. INSIGHTS                                                       │
│ ┌────────────────────────┐ ┌───────────────────────────────────┐ │
│ │ Spending trends        │ │ Recurring payments / anomalies     │ │
│ │ Compare periods        │ │ Evidence + why it matters          │ │
│ └────────────────────────┘ └───────────────────────────────────┘ │
├──────────────────────────────────────────────────────────────────┤
│ 3. CASHFLOW FORECAST — NEXT 30 DAYS                               │
│ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐               │
│ │ Current      │ │ Expected     │ │ Expected     │               │
│ │ Balance      │ │ Inflow       │ │ Outflow      │               │
│ └──────────────┘ └──────────────┘ └──────────────┘               │
│ ┌────────────────────────┐ ┌───────────────────────────────────┐ │
│ │ Expected cashflow +/-   │ │ Projected balance + daily chart   │ │
│ │ amount                  │ │ Show minimum-reserve line         │ │
│ └────────────────────────┘ └───────────────────────────────────┘ │
├──────────────────────────────────────────────────────────────────┤
│ 4. RISK STATUS                                                    │
│ ┌────────────────────┐ ┌───────────────────────────────────────┐ │
│ │ LOW / MEDIUM / HIGH│ │ Reserve margin, breach date, reason    │ │
│ │ Risk indicator     │ │ and suggested next steps              │ │
│ └────────────────────┘ └───────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────┘
```

### Example metrics (illustrative only)

| Metric            | Example | Meaning                                                |
| ----------------- | ------: | ------------------------------------------------------ |
| Total expenses    |  $2,450 | Completed expenses in the selected period              |
| Current balance   |  $3,200 | Latest reliable balance for the selected account scope |
| Expected inflow   |  $4,800 | Forecast receipts over the next 30 days                |
| Expected outflow  |  $4,300 | Forecast payments over the next 30 days                |
| Expected cashflow |   +$500 | Expected inflow minus expected outflow                 |
| Projected balance |  $3,700 | Estimated balance at the end of the forecast horizon   |
| Minimum reserve   |  $1,000 | Required minimum cash buffer                           |
| Reserve margin    | +$2,700 | Projected balance minus minimum reserve                |

## Dataset files and responsibilities

Use `user_id` to filter data to the selected user. Join by date and account where appropriate. Never combine all users' transactions into one user's dashboard.

| File                                   | Purpose                                                                                             | Stages             |
| -------------------------------------- | --------------------------------------------------------------------------------------------------- | ------------------ |
| `flow_cast_user_profiles.csv`        | User selector, account IDs, opening balance, monthly income, rent, minimum reserve                  | Input / all stages |
| `flow_cast_transactions.csv`         | Transactions, categories, merchants, amounts, status, recurring and anomaly fields                  | 1–2               |
| `flow_cast_daily_forecasting.csv`    | Daily inflows/outflows, closing balances, historical features, existing projections and risk labels | 3–4               |
| `flow_cast_income_bill_schedule.csv` | Scheduled income/bills, dates, expected amounts and active status                                   | 3–4               |

### Important columns

- **Profiles:** `user_id`, `opening_checking_balance`, `monthly_income`, `monthly_rent`, `minimum_reserve`, `checking_account_id`, `savings_account_id`
- **Transactions:** `user_id`, `transaction_date`, `description`, `merchant`, `category`, `transaction_type`, `amount`, `status`, `is_recurring`, `is_anomaly`
- **Daily forecasting:** `user_id`, `date`, `cash_inflows`, `cash_outflows`, `closing_balance`, `avg_daily_expense_30d`, `expected_income_next_30d`, `expected_bills_next_30d`, `projected_balance_30d`, `minimum_reserve`, `risk_flag`, `risk_level`
- **Income/bill schedule:** `user_id`, `schedule_type`, `description`, `scheduled_date`, `expected_amount`, `is_active`

---

## Stage 1 — Categorization

**Question:** Where is the user spending money?
**Primary file:** `flow_cast_transactions.csv`
**Supporting file:** `flow_cast_user_profiles.csv`

### Workflow

1. Let the user select one of the 40 synthetic users or upload a CSV.
2. Validate the file and map column names when needed.
3. Filter by `user_id` and the selected date range.
4. Use the existing `category` column. If uploaded data lack categories, use merchant/description rules or a classification model.
5. Aggregate completed expense transactions by category.
6. Display a pie/doughnut chart, category totals and shares, total expenses, and the highest-spending category.
7. Let users click a category to inspect its transactions.

```text
Total expenses = sum of completed expense transactions
Category share (%) = category expense total / total expenses × 100
```

**Rules:** Exclude `transfer_in` and `transfer_out` from income/expense totals and track them separately for balance reconciliation. Do not count salary or refunds as expenses. Refunds are cash inflows, not salary income. Validate status and amount-sign conventions before aggregation.

**Output:** Category spending chart and summary for Stage 2.

## Stage 2 — Insights

**Question:** What patterns or unusual behavior can be discovered beyond the raw transaction list?
**Primary file:** `flow_cast_transactions.csv`
**Supporting files:** `flow_cast_daily_forecasting.csv`, `flow_cast_user_profiles.csv`

Use exploratory data analysis (EDA) to produce evidence-backed insight cards.

### Insight types

- **Spending trends:** Weekly/monthly totals and category changes.
- **Recurring expenses:** Regular payments and their contribution to spending.
- **Unusual transactions:** Amounts that deviate from a user's history.
- **Income versus spending:** Compare inflows and outflows over the same period.
- **Reserve pressure:** Find historical days when the balance approached the minimum reserve.

```text
Month-over-month change (%) =
    (current month total - previous month total)
    / previous month total × 100
```

Handle a zero previous-month total separately. Each insight should state the finding, supporting numbers, why it matters, and an optional action. The synthetic `is_anomaly` label may be used as ground truth to evaluate detection, but not as a model input when predicting that label.

**Output:** Insight cards with evidence and explanations.

## Stage 3 — Cashflow Forecast

**Question:** How much money is expected to come in, go out, and remain over the next 30 days?
**Primary file:** `flow_cast_daily_forecasting.csv`
**Supporting files:** `flow_cast_income_bill_schedule.csv`, `flow_cast_user_profiles.csv`

| Metric            | Definition                                             |
| ----------------- | ------------------------------------------------------ |
| Current balance   | Latest reliable balance for the selected account scope |
| Expected inflow   | Expected cash receipts in the next 30 days             |
| Expected outflow  | Expected cash payments in the next 30 days             |
| Expected cashflow | Expected inflow minus expected outflow                 |
| Projected balance | Estimated balance at the end of the forecast period    |
| Balance change    | Projected balance minus current balance                |
| Minimum reserve   | User's required minimum cash buffer                    |

```text
Expected cashflow = expected inflow - expected outflow
Projected balance = current balance + expected cashflow
Balance change = projected balance - current balance
Reserve margin = projected balance - minimum reserve
```

### Forecast workflow

1. Filter daily history by user and sort chronologically.
2. Establish the forecast date and latest reliable balance.
3. Aggregate active scheduled income and bills falling within the forecast horizon.
4. Estimate variable expenses and other receipts using historical patterns and an appropriate baseline/model.
5. Avoid double-counting scheduled items already included in forecast features.
6. Calculate daily projected balances and the 30-day summary.
7. Plot the daily balance path with a horizontal minimum-reserve line.

**Important:** Positive month-end cashflow does not guarantee the balance stays healthy throughout the month. Track the daily path. Treat `projected_balance_30d` as an existing dataset output and validate its methodology before presenting it as an independently verified prediction. Split time-series data chronologically per user, fit preprocessing on training data only, and avoid features that leak future outcomes.

**Output:** Inflows, outflows, net cashflow, projected balance, daily trajectory and reserve margin.

## Stage 4 — Risk Status

**Question:** Is the user likely to maintain the minimum reserve over the forecast horizon?
**Primary file:** `flow_cast_daily_forecasting.csv`
**Supporting files:** `flow_cast_user_profiles.csv`, `flow_cast_income_bill_schedule.csv`, and Stage 3 forecast output.

```text
Reserve margin = projected balance - minimum reserve
```

Base risk on the **daily projected balance path**, not only the final balance. A temporary reserve breach before a paycheck is important.

### Suggested initial rules

These are proposed starting rules and must be validated against historical data.

| Level            | Suggested condition                                                           | Explanation                                                              |
| ---------------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| **Low**    | Balance stays above reserve throughout the horizon with a healthy buffer      | Forecast indicates a sufficient reserve buffer.                          |
| **Medium** | No breach is projected, but balance approaches reserve or the margin is small | Limited flexibility; review upcoming payments.                           |
| **High**   | Projected balance falls below reserve at any point                            | Possible shortfall; show predicted date and contributing cash movements. |

A small-buffer threshold can be based on a percentage of the reserve or days of typical expenses. Tune it using backtesting rather than treating an arbitrary threshold as validated.

### Risk dashboard should show

- Risk level: Low / Medium / High
- Current and projected balance
- Minimum reserve and reserve margin
- Lowest projected balance during the horizon
- First reserve-breach date, if any
- Contributing scheduled bills or forecast outflows
- Suggested next steps, framed as options rather than guarantees

The supplied `risk_flag` and `risk_level` are rule-derived labels. They can be used to inspect and benchmark the existing labeling logic, but not as inputs when predicting those same targets. Do not use `projected_balance_30d` as a feature if it directly encodes the outcome being predicted.

**Output:** Explainable risk level, evidence, breach timing and suggested actions.

---

## Cross-stage data integrity and modeling rules

1. **User isolation:** Filter every file to the selected `user_id`.
2. **Consistent account scope:** Decide whether balances represent checking only or consolidated accounts. Do not mix scopes without reconciling transfers.
3. **Transaction status:** Define which statuses count as completed cash movements.
4. **Transfers:** Exclude transfers from income/expense totals; track separately for balance calculations.
5. **Refunds:** Treat as inflows, not salary income.
6. **No double-counting:** Reconcile schedules, transactions and forecasting features.
7. **No data leakage:** Do not use target-derived fields as predictors; split forecasting data chronologically.
8. **Reproducibility:** Keep calculations and preprocessing in testable modules.
9. **Honest reporting:** Clearly disclose that the supplied data are synthetic.
10. **Upload validation:** Check columns, dates, numeric amounts, missing values and category availability.
    Implemented as `POST /api/v1/upload/forecast` (forecast + holdout backtest for a new user's CSV);
    CSV format and limits: [`docs/upload_format.md`](docs/upload_format.md).

## Suggested project structure

```text
FLOW_Cast/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   │   ├── flow_cast_transactions.csv
│   │   ├── flow_cast_user_profiles.csv
│   │   ├── flow_cast_daily_forecasting.csv
│   │   └── flow_cast_income_bill_schedule.csv
│   └── processed/
├── notebooks/
│   ├── 01_data_validation.ipynb
│   ├── 02_categorization_eda.ipynb
│   ├── 03_insights_eda.ipynb
│   ├── 04_cashflow_forecasting.ipynb
│   └── 05_risk_evaluation.ipynb
├── src/
│   └── flow_cast/
│       ├── data/
│       │   ├── loader.py
│       │   └── validation.py
│       ├── categorization/service.py
│       ├── insights/service.py
│       ├── forecasting/
│       │   ├── features.py
│       │   └── model.py
│       ├── risk/engine.py
│       └── visualization/charts.py
├── app/
│   ├── main.py
│   └── pages/
│       ├── categorization.py
│       ├── insights.py
│       ├── forecast.py
│       └── risk.py
├── models/
├── tests/
│   ├── test_validation.py
│   ├── test_categorization.py
│   ├── test_forecasting.py
│   └── test_risk.py
└── docs/
    └── workflow.md
```

This is a suggested structure; adjust it to your chosen frontend and deployment. Keep raw data unchanged and do not commit sensitive real financial data or secrets.

## Team members

| Member           | Suggested focus                                                    |
| ---------------- | ------------------------------------------------------------------ |
| Pushan Chandresh | Project coordination, workflow integration and overall development |
| Dakshesh         | Data processing, analytics and/or forecasting implementation       |
| Mihika Ghosh     | Development and integration support                                |

The responsibilities above are a suggested starting point; confirm them with the team. The email is provided as an account identifier, not confirmation that the account has already been added to the repository. Add Mihika through GitHub repository settings and assign appropriate permissions.

### Collaboration practices

- Use feature branches for individual stages.
- Open pull requests into `main` and review changes before merging.
- Document shared interfaces and data schemas.
- Test financial calculations and edge cases.
- Do not commit credentials, private financial data or local environment files.

## Eight-week implementation roadmap

| Timeline   | Deliverable                                                   |
| ---------- | ------------------------------------------------------------- |
| Week 1     | Data inspection, schemas, validation and shared preprocessing |
| Week 2     | Categorization charts and transaction drill-down              |
| Week 3     | EDA and evidence-based insight cards                          |
| Weeks 4–5 | Cashflow baseline, forecast evaluation and daily chart        |
| Week 6     | Risk rules, reserve-breach checks and explanations            |
| Week 7     | Integrate four stages and test all 40 synthetic users         |
| Week 8     | Fix edge cases, improve UI, document results and prepare demo |

## Expected final result

FLOW_Cast should take a user from **understanding past spending**, to **discovering financial patterns**, to **estimating future cashflow**, and finally to **identifying possible reserve shortfalls**.

The final dashboard should answer:

- Where is my money going?
- What patterns should I know about?
- How much money might I have in 30 days?
- Will my projected balance maintain my minimum reserve?

Make calculations transparent, distinguish historical facts from predictions, and explain why a risk status was assigned.
