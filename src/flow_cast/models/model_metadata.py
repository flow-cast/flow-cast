from datetime import datetime, timezone


def build_metadata(model_name: str, metrics: dict, feature_cols: list[str], config: dict) -> dict:
    return {
        "model_name": model_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_columns": feature_cols,
        "metrics": metrics,
        "forecasting_config": config,
    }
