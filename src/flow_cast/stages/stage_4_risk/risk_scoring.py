"""Risk score in [0, 100] from the whole projected path. Weights come from risk_config.yaml."""
import numpy as np
import pandas as pd

from flow_cast.common.paths import load_config


def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def compute_risk_score(projected: pd.DataFrame, reserve: float, breach: dict, config: dict | None = None) -> float:
    cfg = config or load_config("risk_config")
    w = cfg["scoring_weights"]
    scale = max(reserve, 1.0)
    minimum = float(projected["projected_balance"].min())
    horizon = len(projected)
    shortfall = _clip01(breach["max_shortfall"] / scale)
    duration = _clip01(breach["breach_days"] / horizon)
    headroom = max(minimum - reserve, 0.0)
    proximity = _clip01(1.0 - headroom / (cfg["proximity_headroom_multiple"] * scale))
    volatility = _clip01(float(projected["forecasted_net_cashflow"].std(ddof=0)) / scale)
    score = 100.0 * (w["shortfall"] * shortfall + w["duration"] * duration
                     + w["proximity"] * proximity + w["volatility"] * volatility)
    if cfg["critical_if_balance_negative"] and minimum < 0:
        score = max(score, cfg["status_thresholds"]["CRITICAL"])
    return round(score, 1)
