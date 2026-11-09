"""Baselines built from the same lagged information the ML model sees (fair comparison).

Each baseline predicts the *variable* cashflow; the scheduled component is added
afterwards exactly as for the ML model.
"""
import pandas as pd

from flow_cast.common.paths import load_config

BASELINE_COLUMNS = {
    "naive": "variable_net_lag",                    # value 30 days earlier
    "moving_average": "variable_net_mean_30",       # trailing 30-day mean (lagged)
    "day_of_week_mean": "variable_net_dow_mean",    # same-weekday mean (lagged)
}


def baseline_predict(features: pd.DataFrame, method: str | None = None) -> pd.Series:
    method = method or load_config("forecasting_config")["baseline"]["selected"]
    if method not in BASELINE_COLUMNS:
        raise ValueError(f"Unknown baseline '{method}'. Options: {sorted(BASELINE_COLUMNS)}")
    return features[BASELINE_COLUMNS[method]].fillna(0.0)
