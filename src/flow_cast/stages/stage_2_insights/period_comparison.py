"""Compare the latest complete period with the one before it."""
import pandas as pd

from flow_cast.common.constants import EXPENSE


def compare_last_two_months(df: pd.DataFrame) -> pd.DataFrame:
    """Category spending: most recent full month vs the previous one.

    The final month in the data is treated as partial and ignored when the data
    does not reach its last calendar day.
    """
    exp = df[df["flow_class"] == EXPENSE]
    ym = exp["transaction_date"].dt.to_period("M")
    last_date = df["transaction_date"].max()
    months = sorted(ym.unique())
    if last_date != last_date + pd.offsets.MonthEnd(0):
        months = months[:-1]
    if len(months) < 2:
        return pd.DataFrame(columns=["category", "previous", "current", "change_pct", "current_month"])
    prev_m, cur_m = months[-2], months[-1]
    pivot = exp[ym.isin([prev_m, cur_m])].pivot_table(
        index="category", columns=ym, values="amount", aggfunc="sum", fill_value=0.0
    )
    out = pd.DataFrame({"previous": pivot[prev_m], "current": pivot[cur_m]}).reset_index()
    out["change_pct"] = ((out["current"] - out["previous"]) / out["previous"].where(out["previous"] > 0)) * 100
    out["current_month"] = str(cur_m)
    return out.sort_values("change_pct", key=abs, ascending=False).reset_index(drop=True)
