"""Reserve pressure: how often the checking balance sat at or below the minimum reserve.

This is an observation about the past (it bridges to Stage 4); forecasting stays in Stage 3.

The daily closing balance is taken from `balance_after_transaction` of the CHECKING
account (last transaction of each day by timestamp, carried forward over days with no
transactions). It also works for uploaded CSVs that have no daily file.

Why not `closing_balance` from the daily forecasting file? It matches on 96% of
user-days, but on transfer days it holds the SAVINGS balance (the transfer_in leg is the
last row in file order) and carries it forward; all 1,077 mismatches are explained by
this (see evaluation.reserve_source_agreement). `projected_balance_30d` is also not used:
it double-counts bills.
"""
import pandas as pd


def daily_closing_balance(history: pd.DataFrame) -> pd.Series:
    """Closing balance for every calendar day from the first to the last transaction."""
    if history.empty or "balance_after_transaction" not in history.columns:
        return pd.Series(dtype=float)
    sort_cols = [c for c in ("transaction_date", "transaction_timestamp") if c in history.columns]
    ordered = history.sort_values(sort_cols, kind="stable")
    last_per_day = ordered.groupby(ordered["transaction_date"].dt.normalize())["balance_after_transaction"].last()
    days = pd.date_range(last_per_day.index.min(), last_per_day.index.max(), freq="D")
    return last_per_day.reindex(days).ffill()


def _longest_streak(flags: pd.Series) -> int:
    """Longest run of consecutive True values."""
    longest = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest


def analyze_reserve_pressure(history: pd.DataFrame, minimum_reserve: float | None,
                             start=None, end=None) -> dict | None:
    """Days at/below reserve within [start, end]. None when there is no reserve or balance."""
    if minimum_reserve is None or pd.isna(minimum_reserve):
        return None
    balances = daily_closing_balance(history)
    if start is not None:
        balances = balances[balances.index >= pd.Timestamp(start)]
    if end is not None:
        balances = balances[balances.index <= pd.Timestamp(end)]
    if balances.empty:
        return None

    reserve = float(minimum_reserve)
    at_or_below = balances <= reserve
    lowest = float(balances.min())
    return {
        "minimum_reserve": round(reserve, 2),
        "days": len(balances),
        "days_below": int((balances < reserve).sum()),
        "days_at_or_below": int(at_or_below.sum()),
        "pct_at_or_below": round(float(at_or_below.mean()), 4),
        "longest_streak_days": _longest_streak(at_or_below),
        "current_balance": round(float(balances.iloc[-1]), 2),
        "lowest_balance": round(lowest, 2),
        "lowest_balance_date": str(balances.idxmin().date()),
        "max_shortfall": round(max(0.0, reserve - lowest), 2),
        "start_date": str(balances.index.min().date()),
        "end_date": str(balances.index.max().date()),
    }
