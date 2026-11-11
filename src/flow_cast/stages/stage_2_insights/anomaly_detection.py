"""Unusually large expenses: robust (median/MAD) z-score per category.

Median/MAD is used instead of mean/std because the outliers we look for would
inflate a standard deviation and hide themselves.

Recurring bills are excluded from the baseline. Mixing e.g. Internet ($60) and
Electric ($150) in one "Utilities" distribution produced false alarms; bills are
judged by the recurring detector instead. This change is what allowed the threshold
to drop from 6.0 to 3.5 (recall ~0.61 -> ~0.76) while keeping precision at 1.00.

Results are "unusual", never "fraud".
"""
import pandas as pd

from flow_cast.common.constants import EXPENSE
from flow_cast.common.paths import load_config
from flow_cast.stages.stage_2_insights.recurring_payments import _merchant_column, recurring_mask

COLUMNS = ["transaction_date", "merchant", "description", "category", "amount",
           "median", "ratio_to_usual", "robust_z"]


def score_expenses(df: pd.DataFrame, recurring: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every non-recurring expense with its category median, MAD, count and robust z."""
    exp = df[df["flow_class"] == EXPENSE]
    if recurring is not None:
        exp = exp[~recurring_mask(exp, recurring)]
    exp = exp.copy()
    if exp.empty:
        return exp.assign(median=[], mad=[], n=[], robust_z=[])

    grp = exp.groupby("category")["amount"]
    exp["median"] = grp.transform("median")
    exp["mad"] = grp.transform(lambda s: (s - s.median()).abs().median())
    exp["n"] = grp.transform("count")
    # If MAD is 0 (identical amounts), fall back to 10% of the median as the scale.
    scale = exp["mad"].where(exp["mad"] > 0, exp["median"] * 0.1).clip(lower=1e-6)
    exp["robust_z"] = 0.6745 * (exp["amount"] - exp["median"]) / scale
    return exp


def detect_anomalies(df: pd.DataFrame, recurring: pd.DataFrame | None = None,
                     config: dict | None = None) -> pd.DataFrame:
    """Flagged transactions, most unusual first. `df` should be one user's history."""
    cfg = (config or load_config("insights_config"))["anomaly"]
    scored = score_expenses(df, recurring)
    if scored.empty:
        return pd.DataFrame(columns=COLUMNS)
    flagged = scored[(scored["robust_z"] > cfg["zscore_threshold"])
                     & (scored["n"] >= cfg["min_category_transactions"])].copy()
    flagged["merchant"] = flagged[_merchant_column(flagged)]
    flagged["ratio_to_usual"] = (flagged["amount"] / flagged["median"]).round(1)
    return flagged[COLUMNS].sort_values("robust_z", ascending=False).reset_index(drop=True)
