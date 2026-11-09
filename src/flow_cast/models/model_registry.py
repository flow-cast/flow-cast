"""Persist trained artifacts under artifacts/ (generated; never edit by hand)."""
import joblib

from flow_cast.common.paths import load_config, project_path
from flow_cast.common.utils import save_json


def save_artifacts(model, preprocessor, metadata: dict, metrics: dict, training_config: dict) -> None:
    paths = load_config("model_config")["artifacts"]
    for key in ("model_path", "preprocessor_path"):
        project_path(paths[key]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, project_path(paths["model_path"]))
    joblib.dump(preprocessor, project_path(paths["preprocessor_path"]))
    save_json(metadata, project_path(paths["metadata_path"]))
    save_json(metrics, project_path(paths["metrics_path"]))
    save_json(training_config, project_path(paths["training_config_path"]))
