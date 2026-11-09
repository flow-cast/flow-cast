"""Build and persist the feature datasets under data/features/."""
import pandas as pd

from flow_cast.common.paths import load_config, project_path
from flow_cast.features.transaction_features import add_transaction_features
from flow_cast.features.user_features import build_user_features


def build_and_save_features(cleaned: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    # Imported lazily: stage_3 depends on features/, not the other way round at import time.
    from flow_cast.stages.stage_3_forecasting.forecast_features import build_forecast_features
    from flow_cast.stages.stage_3_forecasting.historical_cashflow import build_historical_cashflow
    from flow_cast.stages.stage_3_forecasting.scheduled_cashflow import build_scheduled_daily

    txns, profiles, schedule = cleaned["transactions"], cleaned["user_profiles"], cleaned["schedule"]
    daily = build_historical_cashflow(txns)
    feature_sets = {
        "transaction_features": add_transaction_features(txns),
        "user_features": build_user_features(profiles, daily),
        "cashflow_features": daily,
        "forecast_features": build_forecast_features(
            daily, build_scheduled_daily(schedule, daily["date"].max()), profiles
        ),
    }
    out_dir = project_path(load_config("data_config")["paths"]["features_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in feature_sets.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    return feature_sets
