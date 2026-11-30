"""Leakage-safe lagged cashflow features.

Every statistic for date t is computed from data up to t - lag_days
(shift first, then roll), so the same functions are valid for training rows and
for future dates inside the forecast horizon.

All functions expect `df` sorted by (user_id, date), one row per calendar day per user.
A statistic stays NaN until its window is full (warm-up rows are dropped, never back-filled).
"""
import pandas as pd


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar values are known in advance, so they need no lag."""
    out = df.copy()
    d = out["date"]
    out["day_of_week"] = d.dt.dayofweek
    out["day_of_month"] = d.dt.day
    out["month"] = d.dt.month
    out["week_of_year"] = d.dt.isocalendar().week.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["days_to_month_end"] = d.dt.days_in_month - d.dt.day
    return out


def add_lagged_values(df: pd.DataFrame, col: str, prefix: str, lags: list[int]) -> pd.DataFrame:
    """Add `<prefix>_lag_<n>`: the value of `col` n days earlier."""
    out = df.copy()
    for lag in lags:
        out[f"{prefix}_lag_{lag}"] = out.groupby("user_id")[col].shift(lag)
    return out


def lagged_rolling(
    df: pd.DataFrame, values: pd.Series, window: int, stat: str, lag_days: int,
) -> pd.Series:
    """`series.shift(lag_days).rolling(window).<stat>()` per user."""
    lagged = values.groupby(df["user_id"]).shift(lag_days)
    rolled = lagged.groupby(df["user_id"]).rolling(window, min_periods=window)
    return getattr(rolled, stat)().reset_index(level=0, drop=True)


def _grouped_history_mean(
    df: pd.DataFrame, col: str, key: str, shift_rows: int, window: int, min_periods: int,
) -> pd.Series:
    """Rolling mean over earlier rows of the same (user, `key`) group, skipping `shift_rows` rows."""
    keys = [df["user_id"], df[key]]
    shifted = df.groupby(["user_id", key])[col].shift(shift_rows)
    return (
        shifted.groupby(keys)
        .rolling(window, min_periods=min_periods)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )


def add_lagged_weekday_mean(
    df: pd.DataFrame, col: str, name: str, lag_days: int, window_weeks: int = 13,
) -> pd.DataFrame:
    """Mean of `col` on the same weekday, using weeks at least ceil(lag_days / 7) back.

    Rows of one (user, weekday) group are exactly 7 days apart, so for lag_days=30
    the shift is 5 rows = 35 days.
    """
    out = df.copy()
    lag_weeks = -(-lag_days // 7)
    out[name] = _grouped_history_mean(out, col, "day_of_week", lag_weeks, window_weeks, 4)
    return out


def add_lagged_day_of_month_mean(
    df: pd.DataFrame, col: str, name: str, lag_days: int, window_months: int = 6,
) -> pd.DataFrame:
    """Mean of `col` on the same day of month in earlier months.

    The previous month can be only 28 days back, which would break a 30-day boundary,
    so enough occurrences are skipped to be safe in every month (2 for lag_days=30).
    """
    out = df.copy()
    skip = -(-lag_days // 28)
    out[name] = _grouped_history_mean(out, col, "day_of_month", skip, window_months, 2)
    return out
