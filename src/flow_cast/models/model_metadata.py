from datetime import datetime, timezone

import sklearn


def build_feature_schema(feature_cols: list[str], config: dict) -> dict:
    return {
        "features": feature_cols,
        "target": config["forecast"]["target"],
        "feature_lag_days": config["forecast"]["feature_lag_days"],
    }


def build_metadata(model_name: str, model_key: str, config: dict, report: dict, data) -> dict:
    return {
        "model_name": model_name,
        "model_key": model_key,
        "target": config["forecast"]["target"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "hyperparameters": config["model"]["candidates"][model_key],
        "training_scope": "pooled across users; refitted on all labelled history",
        "refit_rows": len(data),
        "data_through": str(data["date"].max().date()),
        "evaluation_split": report["split"],
        "config": config,
    }
