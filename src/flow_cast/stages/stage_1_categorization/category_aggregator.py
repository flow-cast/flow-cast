import pandas as pd

from flow_cast.common.constants import EXPENSE

CATEGORY_COLUMNS = ["category", "total", "transaction_count", "share", "percentage"]


def aggregate_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Expense totals per category, largest first.

    `share` is a fraction (0-1) and `percentage` is the same value x 100.
    Uses `final_category` when present, otherwise `category`.
    """
    category_column = "final_category" if "final_category" in df.columns else "category"
    expenses = df[df["flow_class"] == EXPENSE]
    if expenses.empty:
        return pd.DataFrame(columns=CATEGORY_COLUMNS)

    totals = (
        expenses.groupby(category_column)["amount"]
        .agg(total="sum", transaction_count="count")
        .rename_axis("category")
        .reset_index()
        .sort_values("total", ascending=False)
        .reset_index(drop=True)
    )
    totals["share"] = totals["total"] / totals["total"].sum()
    totals["percentage"] = (totals["share"] * 100).round(2)
    totals["total"] = totals["total"].round(2)
    return totals[CATEGORY_COLUMNS]


def find_top_category(category_spending: pd.DataFrame) -> dict | None:
    """The highest-spending category, or None when there is no spending."""
    if category_spending.empty:
        return None
    top = category_spending.loc[category_spending["total"].idxmax()]
    return {"name": top["category"], "amount": float(top["total"]), "percentage": float(top["percentage"])}
