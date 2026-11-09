"""Model interface: a scikit-learn Pipeline (imputer [+ scaler] + regressor)."""
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from flow_cast.common.paths import load_config


def build_model(name: str | None = None, config: dict | None = None) -> Pipeline:
    cfg = config or load_config("model_config")
    name = name or cfg["selected_model"]
    params = cfg["candidates"][name]
    imputer = ("imputer", SimpleImputer(strategy="median"))
    if name == "hist_gradient_boosting":
        return Pipeline([imputer, ("model", HistGradientBoostingRegressor(**params))])
    if name == "ridge":
        return Pipeline([imputer, ("scaler", StandardScaler()), ("model", Ridge(**params))])
    raise ValueError(f"Unknown model '{name}'")


def candidate_names(config: dict | None = None) -> list[str]:
    return list((config or load_config("model_config"))["candidates"])
