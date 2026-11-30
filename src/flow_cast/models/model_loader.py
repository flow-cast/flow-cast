import joblib

from flow_cast.common.exceptions import FeatureSchemaError, ModelNotFoundError
from flow_cast.common.paths import load_config, project_path
from flow_cast.common.utils import load_json


def load_forecasting_model(expected_features: list[str] | None = None, config: dict | None = None):
    """Return (model, training metadata).

    Raises ModelNotFoundError if not trained yet, FeatureSchemaError if the saved
    feature schema differs from the features the current code builds.
    """
    paths = (config or load_config("model_config"))["artifacts"]
    files = {k: project_path(paths[k])
             for k in ("model_path", "feature_schema_path", "metadata_path")}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise ModelNotFoundError(
            f"Missing model artifacts {missing}; run scripts/train_forecasting_model.py")
    if expected_features is not None:
        saved = load_json(files["feature_schema_path"])["features"]
        if saved != expected_features:
            raise FeatureSchemaError(
                "Feature schema does not match the trained model; retrain the model")
    return joblib.load(files["model_path"]), load_json(files["metadata_path"])
