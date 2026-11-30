"""Persist trained artifacts under artifacts/ (generated; never edit by hand)."""
import joblib

from flow_cast.common.paths import project_path
from flow_cast.common.utils import save_json


def save_artifacts(
    model, feature_schema: dict, metadata: dict, metrics: dict, paths: dict,
) -> None:
    """Every training run rewrites all four artifacts."""
    model_path = project_path(paths["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    save_json(feature_schema, project_path(paths["feature_schema_path"]))
    save_json(metadata, project_path(paths["metadata_path"]))
    save_json(metrics, project_path(paths["metrics_path"]))
