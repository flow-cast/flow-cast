"""Detect recurring payments by merchant with regular spacing and stable amounts."""
import pandas as pd

from flow_cast.common.paths import load_config


def detect_recurring(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    cfg = (config or load_config("insights_config"))["recurring"]
    exp = df[df["flow_class"] == "expense"].sort_values("transaction_date")
    rows = []
    for (desc, cat), g in exp.groupby(["description", "category"]):
        if len(g) < cfg["min_occurrences"]:
            continue
        gaps = g["transaction_date"].diff().dt.days.dropna()
        median_gap, mean_amt = gaps.median(), g["amount"].mean()
        spread_pct = (g["amount"].max() - g["amount"].min()) / mean_amt * 100
        cadence = next(
            (name for name, days in cfg["interval_days"].items()
             if abs(median_gap - days) <= cfg["interval_tolerance_days"]), None,
        )
        if cadence and spread_pct <= cfg["amount_tolerance_pct"] * 2:
            rows.append({
                "description": desc, "category": cat, "cadence": cadence,
                "occurrences": len(g), "avg_amount": round(mean_amt, 2),
                "last_date": g["transaction_date"].max(),
            })
    cols = ["description", "category", "cadence", "occurrences", "avg_amount", "last_date"]
    return pd.DataFrame(rows, columns=cols).sort_values("avg_amount", ascending=False).reset_index(drop=True)
