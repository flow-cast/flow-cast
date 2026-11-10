"""Stage 1 tests. Small hand-made data so every expected number is obvious."""
import pandas as pd

from flow_cast.stages.stage_1_categorization.category_model import train_and_evaluate
from flow_cast.stages.stage_1_categorization.category_resolver import add_final_category
from flow_cast.stages.stage_1_categorization.service import CategorizationService


def make_transactions(rows: list[tuple]) -> pd.DataFrame:
    """rows: (user_id, merchant, category, transaction_type, amount)"""
    return pd.DataFrame(
        [
            {
                "user_id": user, "account_id": f"{user}-CHK", "transaction_date": pd.Timestamp("2024-01-10"),
                "merchant": merchant, "description": merchant, "category": category,
                "transaction_type": kind, "amount": amount, "status": "completed",
            }
            for user, merchant, category, kind, amount in rows
        ]
    )


def run(rows, user="U001", **kwargs):
    return CategorizationService().run(make_transactions(rows), user, **kwargs)


def test_user_isolation():
    result = run([("U001", "FreshMart", "Groceries", "expense", 100),
                  ("U002", "FreshMart", "Groceries", "expense", 500)])
    assert result.summary["total_spending"] == 100


def test_transfers_are_not_spending():
    result = run([("U001", "FreshMart", "Groceries", "expense", 100),
                  ("U001", "Savings", "Transfer", "transfer_out", 500)])
    assert result.summary["total_spending"] == 100


def test_income_is_not_spending():
    result = run([("U001", "Employer", "Income", "income", 3000),
                  ("U001", "FreshMart", "Groceries", "expense", 100)])
    assert result.summary["total_spending"] == 100


def test_category_totals_are_summed():
    result = run([("U001", "FreshMart", "Groceries", "expense", 50),
                  ("U001", "FreshMart", "Groceries", "expense", 30),
                  ("U001", "Landlord", "Housing", "expense", 500)])
    totals = dict(zip(result.category_spending["category"], result.category_spending["total"]))
    assert totals == {"Groceries": 80, "Housing": 500}


def test_percentages_and_top_category():
    result = run([("U001", "FreshMart", "Groceries", "expense", 50),
                  ("U001", "Landlord", "Housing", "expense", 50),
                  ("U001", "Cinema", "Entertainment", "expense", 100)])
    percentages = dict(zip(result.category_spending["category"], result.category_spending["percentage"]))
    assert percentages == {"Entertainment": 50, "Groceries": 25, "Housing": 25}
    assert result.top_category == {"name": "Entertainment", "amount": 100.0, "percentage": 50.0}


def test_zero_expenses_has_no_division_error():
    result = run([("U001", "Employer", "Income", "income", 3000)])
    assert result.summary["total_spending"] == 0
    assert result.category_spending.empty
    assert result.top_category is None


def test_missing_category_uses_fallback_rule():
    df = make_transactions([("U001", "Walmart Grocery", None, "expense", 20),
                            ("U001", "Mystery Shop", None, "expense", 20)])
    categories = add_final_category(df)["final_category"].tolist()
    assert categories == ["Groceries", "Other"]


def test_text_nan_category_counts_as_missing():
    # The preprocessing step turns NaN into the text "nan".
    df = make_transactions([("U001", "Corner Grocery", "nan", "expense", 20)])
    assert add_final_category(df)["final_category"].iloc[0] == "Groceries"


def test_last_n_days_period():
    old = make_transactions([("U001", "FreshMart", "Groceries", "expense", 100)])
    old["transaction_date"] = pd.Timestamp("2024-01-01")
    new = make_transactions([("U001", "Landlord", "Housing", "expense", 500)])
    result = CategorizationService().run(pd.concat([old, new]), "U001", days=7)
    assert result.summary["total_spending"] == 500


def test_no_model_means_no_metrics():
    assert run([("U001", "FreshMart", "Groceries", "expense", 100)]).to_response()["model_metrics"] is None


def test_ml_model_trains_and_reports_all_metrics():
    merchants = {"Groceries": ["freshmart", "green basket"], "Dining": ["noodle house", "burger place"]}
    rows = [("U001", m, category, "expense", 10) for category, names in merchants.items()
            for m in names for _ in range(10)]
    result = train_and_evaluate(make_transactions(rows))
    metrics = result["tuned_metrics"]
    for key in ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted"):
        assert 0 <= metrics[key] <= 1
    assert len(metrics["confusion_matrix"]) == 2
    assert list(result["final_model"].predict(["freshmart"])) == ["Groceries"]
