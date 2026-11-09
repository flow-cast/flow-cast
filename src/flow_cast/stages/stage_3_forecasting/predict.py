"""Generate the daily forecast for one user."""
import pandas as pd

from flow_cast.common.paths import load_config
from flow_cast.stages.stage_3_forecasting.baseline import baseline_predict
from flow_cast.stages.stage_3_forecasting.forecast_features import (
    TARGET, build_forecast_features, feature_columns,
)
from flow_cast.stages.stage_3_forecasting.scheduled_cashflow import build_scheduled_daily


def build_inference_frame(
    daily: pd.DataFrame, schedule: pd.DataFrame, profiles: pd.DataFrame, user_id: str, horizon: int,
) -> pd.DataFrame:
    """Future rows (the next `horizon` days after the user's last observed day) with features."""
    user_daily = daily[daily["user_id"] == user_id]
    last_date = user_daily["date"].max()
    scheduled = build_scheduled_daily(schedule, last_date + pd.Timedelta(days=horizon))
    feats = build_forecast_features(user_daily, scheduled, profiles, horizon=horizon)
    return feats[feats["date"] > last_date].reset_index(drop=True)


def predict_user(
    daily: pd.DataFrame, schedule: pd.DataFrame, profiles: pd.DataFrame, user_id: str,
    model=None, model_name: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Return (daily forecast frame, name of model/baseline used). Falls back to the baseline if no model."""
    cfg = load_config("forecasting_config")
    future = build_inference_frame(daily, schedule, profiles, user_id, cfg["forecast_horizon_days"])
    if model is not None:
        variable = pd.Series(model.predict(future[feature_columns(cfg)]), index=future.index)
        used = model_name or "ml_model"
    else:
        used = f"baseline:{cfg['baseline']['selected']}"
        variable = baseline_predict(future)
    out = pd.DataFrame({
        "date": future["date"],
        "scheduled_income": future["scheduled_income"],
        "scheduled_bills": future["scheduled_bills"],
        "predicted_variable_cashflow": variable.round(2),
    })
    out["net_cashflow"] = (future["scheduled_net"] + variable).round(2)
    # Inflow/outflow = scheduled items plus the sign of the predicted variable component.
    out["inflow"] = (out["scheduled_income"] + variable.clip(lower=0)).round(2)
    out["outflow"] = (out["scheduled_bills"] + (-variable).clip(lower=0)).round(2)
    return out, used


__all__ = ["predict_user", "build_inference_frame", "TARGET"]
