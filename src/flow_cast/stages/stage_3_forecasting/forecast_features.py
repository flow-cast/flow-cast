"""Forecasting feature frame (training and inference share this code path)."""
import pandas as pd

from flow_cast.common.paths import load_config
from flow_cast.features.cashflow_features import (
    add_calendar_features, add_lagged_dow_mean, add_lagged_rolling_features, add_lagged_value,
)

TARGET = "variable_net_cashflow"
CALENDAR = ["day_of_week", "day_of_month", "month", "is_weekend", "days_to_month_end"]
SCHEDULED = ["scheduled_income", "scheduled_bills", "scheduled_net"]
PROFILE = ["monthly_income", "monthly_rent"]


def feature_columns(config: dict | None = None) -> list[str]:
    cfg = config or load_config("forecasting_config")
    lagged = [f"{p}_{s}_{w}" for p in ("variable_net", "expenses")
              for w in cfg["rolling_windows"] for s in ("mean", "std")]
    return CALENDAR + SCHEDULED + lagged + ["variable_net_lag", "variable_net_dow_mean"] + PROFILE


def extend_with_future(daily: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Append `horizon` future calendar days per user (cashflow columns left NaN)."""
    futures = []
    for user_id, g in daily.groupby("user_id"):
        dates = pd.date_range(g["date"].max() + pd.Timedelta(days=1), periods=horizon, freq="D")
        futures.append(pd.DataFrame({"user_id": user_id, "date": dates}))
    return pd.concat([daily, *futures], ignore_index=True).sort_values(["user_id", "date"]).reset_index(drop=True)


def build_forecast_features(
    daily: pd.DataFrame, scheduled_daily: pd.DataFrame, profiles: pd.DataFrame,
    horizon: int = 0, config: dict | None = None,
) -> pd.DataFrame:
    """Features + target. With horizon > 0, future rows are appended with NaN target."""
    cfg = config or load_config("forecasting_config")
    lag = cfg["feature_lag_days"]
    df = extend_with_future(daily, horizon) if horizon else daily.sort_values(["user_id", "date"]).copy()
    df = df.merge(scheduled_daily, on=["user_id", "date"], how="left")
    df[["scheduled_income", "scheduled_bills"]] = df[["scheduled_income", "scheduled_bills"]].fillna(0.0)
    df["scheduled_net"] = df["scheduled_income"] - df["scheduled_bills"]
    df[TARGET] = df["net_cashflow"] - df["scheduled_net"]   # NaN on future rows
    df = add_calendar_features(df)
    df = add_lagged_rolling_features(
        df, {TARGET: "variable_net", "expenses": "expenses"}, cfg["rolling_windows"], lag
    )
    df = add_lagged_value(df, TARGET, "variable_net_lag", lag)
    df = add_lagged_dow_mean(df, TARGET, "variable_net_dow_mean", lag)
    return df.merge(profiles[["user_id", *PROFILE]], on="user_id", how="left")
