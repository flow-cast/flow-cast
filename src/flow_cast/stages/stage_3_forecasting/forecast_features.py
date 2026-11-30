"""Forecasting feature frame. Training and inference share this single code path."""
import pandas as pd

from flow_cast.common.exceptions import DataValidationError
from flow_cast.common.paths import load_config
from flow_cast.features.cashflow_features import (
    add_calendar_features,
    add_lagged_day_of_month_mean,
    add_lagged_values,
    add_lagged_weekday_mean,
    lagged_rolling,
)
from flow_cast.stages.stage_3_forecasting.target import TARGET, add_target

CALENDAR = ["day_of_week", "day_of_month", "month", "week_of_year", "is_weekend",
            "days_to_month_end"]
SCHEDULED = ["scheduled_inflow", "scheduled_outflow", "scheduled_net"]
PROFILE = ["monthly_income", "monthly_rent"]


def feature_columns(config: dict | None = None) -> list[str]:
    """Model inputs, in training order. user_id, dates and same-day actuals are never inputs."""
    cfg = (config or load_config("model_config"))["features"]
    w = cfg["stats_window"]
    lags = [f"variable_net_lag_{n}" for n in cfg["lags"]]
    rolling = [f"variable_net_{s}_{n}" for n in cfg["rolling_windows"] for s in ("mean", "std")]
    stats = [f"variable_net_{s}_{w}" for s in ("min", "max", "median")]
    stats += [f"{p}_{w}" for p in ("positive_freq", "negative_freq", "inflow_mean",
                                   "outflow_mean", "outflow_std")]
    seasonal = ["variable_net_dow_mean", "variable_net_dom_mean"]
    candidates = CALENDAR + SCHEDULED + lags + rolling + stats + seasonal + PROFILE
    return [c for c in candidates if c not in cfg.get("excluded", [])]


def extend_with_future(daily: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Append `horizon` future calendar days per user (cashflow columns left NaN)."""
    futures = []
    for user_id, g in daily.groupby("user_id"):
        start = g["date"].max() + pd.Timedelta(days=1)
        futures.append(pd.DataFrame(
            {"user_id": user_id, "date": pd.date_range(start, periods=horizon, freq="D")}
        ))
    return pd.concat([daily, *futures], ignore_index=True)


def _check_daily(df: pd.DataFrame) -> None:
    """Row-based lags are only day-based if every user has exactly one row per calendar day."""
    if df.duplicated(["user_id", "date"]).any():
        raise DataValidationError("daily cashflow has duplicate (user_id, date) rows")
    gaps = df.groupby("user_id")["date"].diff().dropna()
    if (gaps != pd.Timedelta(days=1)).any():
        raise DataValidationError("daily cashflow has missing calendar days")


def build_forecast_features(
    daily: pd.DataFrame, scheduled_daily: pd.DataFrame, profiles: pd.DataFrame,
    horizon: int = 0, config: dict | None = None,
) -> pd.DataFrame:
    """Features + target. With horizon > 0, future rows are appended with a NaN target."""
    config = config or load_config("model_config")
    cfg, lag = config["features"], config["forecast"]["feature_lag_days"]
    if horizon > lag:
        raise DataValidationError(f"horizon {horizon} exceeds the feature lag of {lag} days")
    if min(cfg["lags"]) < lag:
        raise DataValidationError(f"all lags must be >= feature_lag_days ({lag})")

    df = extend_with_future(daily, horizon) if horizon else daily
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    _check_daily(df)
    df = add_calendar_features(add_target(df, scheduled_daily))
    df = add_lagged_values(df, TARGET, "variable_net", cfg["lags"])

    def roll(values: pd.Series, window: int, stat: str) -> pd.Series:
        return lagged_rolling(df, values, window, stat, lag)

    for window in cfg["rolling_windows"]:
        for stat in ("mean", "std"):
            df[f"variable_net_{stat}_{window}"] = roll(df[TARGET], window, stat)
    w = cfg["stats_window"]
    for stat in ("min", "max", "median"):
        df[f"variable_net_{stat}_{w}"] = roll(df[TARGET], w, stat)
    known = df[TARGET].notna()
    df[f"positive_freq_{w}"] = roll((df[TARGET] > 0).astype(float).where(known), w, "mean")
    df[f"negative_freq_{w}"] = roll((df[TARGET] < 0).astype(float).where(known), w, "mean")
    df[f"inflow_mean_{w}"] = roll(df["income"] + df["refunds"], w, "mean")
    df[f"outflow_mean_{w}"] = roll(df["expenses"], w, "mean")
    df[f"outflow_std_{w}"] = roll(df["expenses"], w, "std")

    df = add_lagged_weekday_mean(df, TARGET, "variable_net_dow_mean", lag,
                                 cfg["weekday_window_weeks"])
    df = add_lagged_day_of_month_mean(df, TARGET, "variable_net_dom_mean", lag,
                                      cfg["day_of_month_window_months"])
    # Days 29-31 recur rarely; until they have history, use the (older, safe) weekday mean.
    df["variable_net_dom_mean"] = df["variable_net_dom_mean"].fillna(df["variable_net_dow_mean"])
    return df.merge(profiles[["user_id", *PROFILE]], on="user_id", how="left")
