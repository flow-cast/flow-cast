"""Robust (median/MAD) z-score anomaly detection on expense amounts per category."""
import pandas as pd

from flow_cast.common.paths import load_config


def detect_anomalies(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    cfg = (config or load_config("insights_config"))["anomaly"]
    exp = df[df["flow_class"] == "expense"].copy()
    grp = exp.groupby("category")["amount"]
    exp["median"] = grp.transform("median")
    exp["mad"] = grp.transform(lambda s: (s - s.median()).abs().median())
    exp["n"] = grp.transform("count")
    scale = exp["mad"].where(exp["mad"] > 0, exp["median"] * 0.1).clip(lower=1e-6)
    exp["robust_z"] = 0.6745 * (exp["amount"] - exp["median"]) / scale
    flagged = exp[(exp["robust_z"] > cfg["zscore_threshold"]) & (exp["n"] >= cfg["min_category_transactions"])]
    cols = ["transaction_date", "description", "category", "amount", "median", "robust_z"]
    return flagged[cols].sort_values("robust_z", ascending=False).reset_index(drop=True)
