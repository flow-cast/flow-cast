"""Cleaning of raw datasets. Always returns copies; never mutates the input."""
import pandas as pd

from flow_cast.common.paths import load_config


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    cfg = load_config("data_config")["validation"]
    out = df.drop_duplicates(subset="transaction_id").copy()
    out = out[out["status"].isin(cfg["allowed_status"])]
    out["transaction_type"] = out["transaction_type"].str.strip().str.lower()
    out["amount"] = out["amount"].astype(float).abs()
    return out.sort_values(["user_id", "transaction_date"]).reset_index(drop=True)


def clean_schedule(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["is_active"].astype(bool)].drop_duplicates(subset="schedule_id").copy()
    out["expected_amount"] = out["expected_amount"].astype(float).abs()
    return out.sort_values(["user_id", "scheduled_date"]).reset_index(drop=True)


def clean_user_profiles(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(subset="user_id").reset_index(drop=True)


def clean_daily_forecasting(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.drop_duplicates(subset=["user_id", "date"])
        .sort_values(["user_id", "date"])
        .reset_index(drop=True)
    )


CLEANERS = {
    "transactions": clean_transactions,
    "schedule": clean_schedule,
    "user_profiles": clean_user_profiles,
    "daily_forecasting": clean_daily_forecasting,
}


def clean_dataset(df: pd.DataFrame, name: str) -> pd.DataFrame:
    return CLEANERS[name](df)
