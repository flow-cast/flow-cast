"""Totals over classified transactions. Transfers are excluded from income and spending."""
import pandas as pd

from flow_cast.common.constants import EXPENSE, INCOME, REFUND, TRANSFER
from flow_cast.common.utils import round_money


def _sum(df: pd.DataFrame, flow_class: str) -> float:
    return float(df.loc[df["flow_class"] == flow_class, "amount"].sum())


def calculate_totals(df: pd.DataFrame) -> dict:
    income, spending, refunds = _sum(df, INCOME), _sum(df, EXPENSE), _sum(df, REFUND)
    return {
        "total_income": round_money(income),
        "total_spending": round_money(spending),
        "total_refunds": round_money(refunds),
        "total_transfers": round_money(_sum(df, TRANSFER)),
        "net_cashflow": round_money(income + refunds - spending),
        "transaction_count": int(len(df)),
    }


def daily_spending(df: pd.DataFrame) -> pd.Series:
    exp = df[df["flow_class"] == EXPENSE]
    return exp.groupby("transaction_date")["amount"].sum()


def monthly_spending(df: pd.DataFrame) -> pd.Series:
    exp = df[df["flow_class"] == EXPENSE]
    return exp.groupby(exp["transaction_date"].dt.to_period("M").astype(str))["amount"].sum()


def monthly_income(df: pd.DataFrame) -> pd.Series:
    inc = df[df["flow_class"] == INCOME]
    return inc.groupby(inc["transaction_date"].dt.to_period("M").astype(str))["amount"].sum()
