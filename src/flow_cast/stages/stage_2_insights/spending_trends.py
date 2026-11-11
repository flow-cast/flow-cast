import numpy as np
import pandas as pd

from flow_cast.common.constants import EXPENSE


def _expenses(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["flow_class"] == EXPENSE]


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly income, spending and month-over-month spending change (%)."""
    d = df.assign(year_month=df["transaction_date"].dt.to_period("M").astype(str))
    spend = _expenses(d).groupby("year_month")["amount"].sum().rename("spending")
    income = d[d["flow_class"] == "income"].groupby("year_month")["amount"].sum().rename("income")
    out = pd.concat([income, spend], axis=1).fillna(0.0).sort_index().reset_index()
    # A month after a $0 month has no meaningful % change: keep NaN, never infinity.
    out["spending_change_pct"] = (out["spending"].pct_change() * 100).replace([np.inf, -np.inf], np.nan)
    return out


def weekly_trend(df: pd.DataFrame) -> pd.Series:
    exp = _expenses(df)
    return exp.set_index("transaction_date")["amount"].resample("W").sum()


def daily_trend(df: pd.DataFrame) -> pd.Series:
    exp = _expenses(df)
    return exp.groupby("transaction_date")["amount"].sum()


def category_monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    exp = _expenses(df)
    ym = exp["transaction_date"].dt.to_period("M").astype(str)
    return exp.pivot_table(index=ym, columns="category", values="amount", aggfunc="sum", fill_value=0.0)


def rolling_spending(df: pd.DataFrame, windows=(7, 14, 30)) -> pd.DataFrame:
    """Daily spending (zero-filled) with trailing rolling means, e.g. `rolling_7d`."""
    daily = daily_trend(df)
    if daily.empty:
        return pd.DataFrame(columns=["spending", *[f"rolling_{w}d" for w in windows]])
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"), fill_value=0.0)
    out = daily.rename("spending").to_frame()
    for w in windows:
        out[f"rolling_{w}d"] = out["spending"].rolling(w, min_periods=1).mean()
    return out
