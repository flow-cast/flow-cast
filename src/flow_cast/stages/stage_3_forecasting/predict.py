"""Generate the daily forecast for one user."""
import numpy as np
import pandas as pd

from flow_cast.common.paths import load_config
from flow_cast.stages.stage_3_forecasting.baseline import baseline_predict
from flow_cast.stages.stage_3_forecasting.forecast_features import (
    build_forecast_features,
    feature_columns,
)
from flow_cast.stages.stage_3_forecasting.scheduled_cashflow import build_scheduled_daily


def build_inference_frame(
    daily: pd.DataFrame, schedule: pd.DataFrame, profiles: pd.DataFrame, user_id: str,
    horizon: int, config: dict | None = None,
) -> pd.DataFrame:
    """The next `horizon` days after the user's last observed day, with features."""
    user_daily = daily[daily["user_id"] == user_id]
    last_date = user_daily["date"].max()
    user_schedule = schedule[schedule["user_id"] == user_id]
    scheduled = build_scheduled_daily(user_schedule, last_date + pd.Timedelta(days=horizon))
    feats = build_forecast_features(user_daily, scheduled, profiles, horizon=horizon,
                                    config=config)
    return feats[feats["date"] > last_date].reset_index(drop=True)


def derive_cashflows(
    dates: pd.Series, scheduled_inflow: pd.Series, scheduled_outflow: pd.Series,
    predicted_variable: pd.Series,
) -> pd.DataFrame:
    """Deterministic business logic: every output comes from the one ML prediction.

    Amounts are rounded to cents first, so the identities hold exactly in the output.
    """
    variable = predicted_variable.round(2)
    inflow = scheduled_inflow.round(2)
    outflow = scheduled_outflow.round(2)
    out = pd.DataFrame({
        "date": dates,
        "scheduled_inflow": inflow,
        "scheduled_outflow": outflow,
        "predicted_variable_net": variable,
        "forecasted_inflow": (inflow + variable.clip(lower=0)).round(2),
        "forecasted_outflow": (outflow + (-variable).clip(lower=0)).round(2),
        "expected_outflow": outflow,   # known/recurring scheduled expenses only
    })
    out["forecasted_net_cashflow"] = (out["forecasted_inflow"]
                                      - out["forecasted_outflow"]).round(2)
    return out


def predict_user(
    daily: pd.DataFrame, schedule: pd.DataFrame, profiles: pd.DataFrame, user_id: str,
    model=None, horizon: int | None = None, config: dict | None = None,
) -> pd.DataFrame:
    """Daily forecast for one user. With model=None the configured baseline is used."""
    config = config or load_config("model_config")
    horizon = horizon or config["forecast"]["horizon_days"]
    future = build_inference_frame(daily, schedule, profiles, user_id, horizon, config)
    if model is not None:
        values = model.predict(future[feature_columns(config)])
    else:
        values = baseline_predict(future, config=config).to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("forecast produced non-finite values")
    return derive_cashflows(future["date"], future["scheduled_inflow"],
                            future["scheduled_outflow"], pd.Series(values, index=future.index))
