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
    out["spending_change_pct"] = out["spending"].pct_change() * 100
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
