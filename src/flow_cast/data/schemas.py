"""Required columns for each raw dataset."""

REQUIRED_COLUMNS: dict[str, list[str]] = {
    "transactions": [
        "transaction_id", "user_id", "account_id", "transaction_date", "description",
        "category", "transaction_type", "amount", "status", "balance_after_transaction",
    ],
    "user_profiles": [
        "user_id", "checking_account_id", "opening_checking_balance",
        "monthly_income", "monthly_rent", "minimum_reserve",
    ],
    "schedule": [
        "schedule_id", "user_id", "schedule_type", "description",
        "scheduled_date", "expected_amount", "is_active",
    ],
    "daily_forecasting": [
        "user_id", "date", "total_expenses", "total_income", "refunds",
        "cash_inflows", "cash_outflows", "closing_balance", "minimum_reserve",
    ],
}

SCHEDULE_INCOME = "expected_income"
SCHEDULE_BILL = "upcoming_bill"
