import joblib

from flow_cast.common.exceptions import ModelNotFoundError
from flow_cast.common.paths import load_config, project_path
from flow_cast.common.utils import load_json


def load_forecasting_model():
    """Return (model, metadata). Raises ModelNotFoundError if not trained yet."""
    paths = load_config("model_config")["artifacts"]
    model_path = project_path(paths["model_path"])
    if not model_path.exists():
        raise ModelNotFoundError(f"No trained model at {model_path}; run scripts/train_forecasting_model.py")
    return joblib.load(model_path), load_json(project_path(paths["metadata_path"]))
