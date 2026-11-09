"""Daily historical cashflow from transactions.

net_cashflow = income + refunds - expenses.
Transfers are excluded (they move money between the user's own accounts) and
reported separately, so nothing is counted as both income and a transfer.
"""
import pandas as pd

from flow_cast.stages.stage_1_categorization.filters import filter_checking
from flow_cast.stages.stage_1_categorization.transaction_classifier import TransactionClassifier


def build_historical_cashflow(transactions: pd.DataFrame, end_date=None) -> pd.DataFrame:
    """One row per user per calendar day (zero-filled) up to `end_date` (default: last data date)."""
    classified = TransactionClassifier().classify(filter_checking(transactions))
    pivot = (
        classified.pivot_table(
            index=["user_id", "transaction_date"], columns="flow_class", values="amount",
            aggfunc="sum", fill_value=0.0,
        )
        .reindex(columns=["income", "refund", "expense", "transfer"], fill_value=0.0)
    )
    end = pd.Timestamp(end_date) if end_date is not None else classified["transaction_date"].max()
    frames = []
    for user_id, g in pivot.groupby(level="user_id"):
        g = g.droplevel("user_id")
        full = g.reindex(pd.date_range(g.index.min(), end, freq="D"), fill_value=0.0)
        full.index.name = "date"
        full["user_id"] = user_id
        frames.append(full.reset_index())
    daily = pd.concat(frames, ignore_index=True).rename(
        columns={"refund": "refunds", "expense": "expenses", "transfer": "transfers"}
    )
    daily["net_cashflow"] = daily["income"] + daily["refunds"] - daily["expenses"]
    return daily[["user_id", "date", "income", "refunds", "expenses", "transfers", "net_cashflow"]]


def current_balances(transactions: pd.DataFrame) -> pd.Series:
    """Latest checking balance per user (balance_after_transaction of the last transaction)."""
    sort_cols = [c for c in ("transaction_date", "transaction_timestamp") if c in transactions]
    chk = filter_checking(transactions).sort_values(sort_cols)
    return chk.groupby("user_id")["balance_after_transaction"].last()
