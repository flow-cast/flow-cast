"""Row-level transaction features (use only information on the row itself)."""
import pandas as pd


def add_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    d = out["transaction_date"]
    out["month"] = d.dt.month
    out["day_of_week"] = d.dt.dayofweek
    out["is_weekend"] = out["day_of_week"] >= 5
    out["year_month"] = d.dt.to_period("M").astype(str)
    return out
