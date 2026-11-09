"""Leakage-safe lagged cashflow features.

Every rolling statistic for date t is computed from data up to t - lag_days
(shift-then-roll), so the same function is valid for training rows and for
future dates inside the forecast horizon.
"""
import pandas as pd


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    d = out["date"]
    out["day_of_week"] = d.dt.dayofweek
    out["day_of_month"] = d.dt.day
    out["month"] = d.dt.month
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["days_to_month_end"] = d.dt.days_in_month - d.dt.day
    return out


def add_lagged_rolling_features(
    df: pd.DataFrame, value_cols: dict[str, str], windows: list[int], lag_days: int,
) -> pd.DataFrame:
    """For each {column: feature_prefix} add `<prefix>_mean_<w>` and `<prefix>_std_<w>`.

    `df` must be sorted by (user_id, date) with one row per calendar day per user.
    """
    out = df.copy()
    for col, prefix in value_cols.items():
        lagged = out.groupby("user_id")[col].shift(lag_days)
        for w in windows:
            rolled = lagged.groupby(out["user_id"]).rolling(w, min_periods=7)
            out[f"{prefix}_mean_{w}"] = rolled.mean().reset_index(level=0, drop=True)
            out[f"{prefix}_std_{w}"] = rolled.std().reset_index(level=0, drop=True)
    return out


def add_lagged_value(df: pd.DataFrame, col: str, name: str, lag_days: int) -> pd.DataFrame:
    out = df.copy()
    out[name] = out.groupby("user_id")[col].shift(lag_days)
    return out


def add_lagged_dow_mean(
    df: pd.DataFrame, col: str, name: str, lag_days: int, window_weeks: int = 13,
) -> pd.DataFrame:
    """Mean of `col` over the same weekday in previous weeks, lagged by >= lag_days.

    Each (user, weekday) group is spaced exactly 7 days apart, so shifting by
    ceil(lag_days / 7) rows is a lag of at least `lag_days`.
    """
    out = df.copy()
    lag_weeks = -(-lag_days // 7)
    grouped = out.groupby(["user_id", "day_of_week"])[col]
    out[name] = (
        grouped.shift(lag_weeks)
        .groupby([out["user_id"], out["day_of_week"]])
        .rolling(window_weeks, min_periods=4)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    return out
