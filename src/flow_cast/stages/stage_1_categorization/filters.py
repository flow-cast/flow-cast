"""Transaction filtering helpers."""
import pandas as pd

from flow_cast.common.paths import load_config


def filter_user(df: pd.DataFrame, user_id: str) -> pd.DataFrame:
    return df[df["user_id"] == user_id]


def filter_checking(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the checking account only; savings rows only hold the other leg of transfers."""
    suffix = load_config("data_config")["validation"]["checking_account_suffix"]
    return df[df["account_id"].str.endswith(suffix)]


def filter_dates(df: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    out = df
    if start is not None:
        out = out[out["transaction_date"] >= pd.Timestamp(start)]
    if end is not None:
        out = out[out["transaction_date"] <= pd.Timestamp(end)]
    return out


def filter_flow_class(df: pd.DataFrame, flow_classes: list[str]) -> pd.DataFrame:
    return df[df["flow_class"].isin(flow_classes)]


def filter_categories(df: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    return df[df["category"].isin(categories)]
