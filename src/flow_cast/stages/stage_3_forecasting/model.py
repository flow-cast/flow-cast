"""Model factory: a scikit-learn Pipeline (imputer [+ scaler] + regressor)."""
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from flow_cast.common.paths import load_config

MODEL_CLASSES = {
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "ridge": Ridge,
}


def build_model(name: str | None = None, config: dict | None = None) -> Pipeline:
    cfg = (config or load_config("model_config"))["model"]
    name = name or cfg["selected"]
    if name not in MODEL_CLASSES:
        raise ValueError(f"Unknown model '{name}'")
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if name == "ridge":
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", MODEL_CLASSES[name](**cfg["candidates"][name])))
    return Pipeline(steps)


def display_name(name: str) -> str:
    return MODEL_CLASSES[name].__name__


def candidate_names(config: dict | None = None) -> list[str]:
    return list((config or load_config("model_config"))["model"]["candidates"])
