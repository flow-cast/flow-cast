"""Baselines built from the same lagged information the ML model sees.

Each baseline predicts the *variable* cashflow; the scheduled component is added
afterwards exactly as for the ML model.

`schedule_only` (variable = 0) is not a baseline to beat: it is the fixed reference
of the relative score.
"""
import pandas as pd

from flow_cast.common.paths import load_config

REQUIRED_BASELINES = ["naive", "moving_average", "weekday_mean"]
BASELINE_COLUMNS = {
    "naive": "variable_net_lag_30",              # value 30 days earlier
    "moving_average": "variable_net_mean_30",    # mean of days t-59 .. t-30
    "weekday_mean": "variable_net_dow_mean",     # same weekday, >= 35 days old
    "day_of_month_mean": "variable_net_dom_mean",  # extra, stricter: same day of month
}
REFERENCE = "schedule_only"


def baseline_predict(
    features: pd.DataFrame, method: str | None = None, config: dict | None = None,
) -> pd.Series:
    config = config or load_config("model_config")
    method = method or config["baseline"]["fallback"]
    if method == REFERENCE:
        return pd.Series(0.0, index=features.index)
    if method not in BASELINE_COLUMNS:
        raise ValueError(f"Unknown baseline '{method}'. Options: {sorted(BASELINE_COLUMNS)}")
    column = BASELINE_COLUMNS[method]
    if method == "moving_average":
        column = f"variable_net_mean_{config['baseline']['moving_average_window']}"
    return features[column]
