"""Detect recurring payments: same merchant, regular cadence, roughly stable amount.

The key signal is *cadence regularity*. In the data, every recurring bill lands on a
fixed day of the month (gap std < 1 day), while frequent discretionary merchants
(ATM fees, restaurants) repeat at irregular gaps (std > 9 days). The amount check is
deliberately loose because utility and insurance bills vary by up to ~100% min-to-max;
the old "max-min within 20%" rule missed Electric, Water, Mobile and Insurance.
"""
import pandas as pd

from flow_cast.common.constants import EXPENSE
from flow_cast.common.paths import load_config

DAYS_PER_MONTH = 365.25 / 12
COLUMNS = ["merchant", "category", "cadence", "occurrences", "avg_amount", "amount_cv",
           "monthly_amount", "last_date", "is_active"]


def _merchant_column(df: pd.DataFrame) -> str:
    """Prefer `merchant`; uploaded files may only have `description`."""
    return "merchant" if "merchant" in df.columns else "description"


def detect_recurring(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """One row per recurring merchant, largest monthly cost first.

    `df` should be one user's full history: cadence cannot be seen in a 30-day slice.
    """
    cfg = (config or load_config("insights_config"))["recurring"]
    exp = df[df["flow_class"] == EXPENSE].sort_values("transaction_date")
    if exp.empty:
        return pd.DataFrame(columns=COLUMNS)
    history_end = df["transaction_date"].max()

    rows = []
    for (merchant, category), g in exp.groupby([_merchant_column(exp), "category"]):
        if len(g) < cfg["min_occurrences"]:
            continue
        gaps = g["transaction_date"].diff().dt.days.dropna()
        median_gap = gaps.median()
        cadence = next(
            (name for name, days in cfg["interval_days"].items()
             if abs(median_gap - days) <= cfg["interval_tolerance_days"]), None,
        )
        regular = gaps.std(ddof=0) <= cfg["max_gap_std_days"]
        mean_amount = g["amount"].mean()
        amount_cv = g["amount"].std(ddof=0) / mean_amount if mean_amount > 0 else 0.0
        if not (cadence and regular and amount_cv <= cfg["max_amount_cv"]):
            continue

        interval = cfg["interval_days"][cadence]
        last_date = g["transaction_date"].max()
        rows.append({
            "merchant": merchant,
            "category": category,
            "cadence": cadence,
            "occurrences": len(g),
            "avg_amount": round(mean_amount, 2),
            "amount_cv": round(amount_cv, 3),
            # Normalise weekly/biweekly payments to a monthly cost.
            "monthly_amount": round(mean_amount * DAYS_PER_MONTH / interval, 2),
            "last_date": last_date,
            # A payment that has not appeared for two cycles has probably stopped.
            "is_active": (history_end - last_date).days <= 2 * interval,
        })
    out = pd.DataFrame(rows, columns=COLUMNS)
    return out.sort_values("monthly_amount", ascending=False).reset_index(drop=True)


def recurring_mask(df: pd.DataFrame, recurring: pd.DataFrame) -> pd.Series:
    """True for expense rows that belong to a detected recurring payment."""
    if recurring.empty:
        return pd.Series(False, index=df.index)
    keys = set(zip(recurring["merchant"], recurring["category"]))
    pairs = zip(df[_merchant_column(df)], df["category"])
    return (df["flow_class"] == EXPENSE) & pd.Series([p in keys for p in pairs], index=df.index)
