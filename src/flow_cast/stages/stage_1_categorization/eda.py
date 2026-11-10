"""Exploratory data analysis helpers (numbers only; charts live in charts.py)."""
import pandas as pd


def summarize_transactions(df: pd.DataFrame) -> dict:
    """The minimum EDA checks from the README, as one dictionary."""
    return {
        "rows": len(df),
        "users": int(df["user_id"].nunique()),
        "date_range": (str(df["transaction_date"].min().date()), str(df["transaction_date"].max().date())),
        "missing_values": df.isna().sum()[lambda s: s > 0].to_dict(),
        "category_counts": df["category"].value_counts().to_dict(),
        "transaction_type_counts": df["transaction_type"].value_counts().to_dict(),
        "status_counts": df["status"].value_counts().to_dict(),
        "amount_stats": df["amount"].describe().round(2).to_dict(),
    }


def class_imbalance_ratio(category_counts: dict) -> float:
    """Largest category size divided by smallest. 1.0 means perfectly balanced."""
    counts = list(category_counts.values())
    return max(counts) / min(counts)
