import pandas as pd

from flow_cast.common.constants import EXPENSE


def aggregate_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Expense totals per category, largest first, with share of total spending."""
    exp = df[df["flow_class"] == EXPENSE]
    agg = (
        exp.groupby("category")["amount"]
        .agg(total="sum", transaction_count="count")
        .reset_index()
        .sort_values("total", ascending=False)
        .reset_index(drop=True)
    )
    agg["share"] = agg["total"] / agg["total"].sum() if len(agg) else 0.0
    agg["total"] = agg["total"].round(2)
    return agg
