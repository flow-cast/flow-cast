"""Risk score in [0, 100] from the whole projected path. Weights come from risk_config.yaml.

    score = 100 * ( w_shortfall  * depth
                  + w_duration   * days_below / horizon
                  + w_proximity  * closeness
                  + w_volatility * sigma / reserve )

Each term is clipped to [0, 1]. With weights summing to 1 the score is therefore in [0, 100].
"reserve" in the denominators is max(reserve, reserve_normalization_floor) so a zero reserve
never divides by zero.

- depth      = deepest shortfall below the reserve / reserve (0 when never below).
- closeness  = 1 - headroom / (proximity_headroom_multiple * reserve), where headroom is how far
               the *lowest* projected balance stays above the reserve (0 if it breaches). A breach
               gives closeness 1; a lowest point >= multiple x reserve above it gives 0.
- sigma      = population std (ddof=0) of the daily projected balance path, or of the daily
               forecasted net cashflow, as set by `volatility_basis`. One forecast day gives 0.

The negative-balance rule is not part of the score: it is applied to the status
(thresholds.classify) so the score always equals the sum of its component contributions.
"""
import numpy as np
import pandas as pd

from flow_cast.common.exceptions import DataValidationError
from flow_cast.stages.stage_4_risk.config import COMPONENTS, load_risk_config
from flow_cast.stages.stage_4_risk.schemas import RiskComponent

VOLATILITY_COLUMNS = {"projected_balance": "projected_balance",
                      "net_cashflow": "forecasted_net_cashflow"}


def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def normalization_scale(reserve: float, config: dict) -> float:
    return max(float(reserve), float(config["reserve_normalization_floor"]))


def compute_components(projected: pd.DataFrame, reserve: float, breach: dict,
                       config: dict | None = None) -> dict[str, float]:
    """The four scoring terms, each in [0, 1], unrounded."""
    cfg = load_risk_config(config)
    scale = normalization_scale(reserve, cfg)
    horizon = len(projected)
    minimum = float(projected["projected_balance"].min())

    column = VOLATILITY_COLUMNS[cfg["volatility_basis"]]
    if column not in projected.columns:
        raise DataValidationError(f"volatility_basis '{cfg['volatility_basis']}' needs column '{column}'")
    sigma = float(projected[column].std(ddof=0))

    headroom = max(minimum - reserve, 0.0)
    return {
        "shortfall": _clip01(breach["max_shortfall"] / scale),
        "duration": _clip01(breach["breach_days"] / horizon),
        "proximity": _clip01(1.0 - headroom / (cfg["proximity_headroom_multiple"] * scale)),
        "volatility": _clip01(sigma / scale),
    }


def weighted_score(components: dict[str, float], config: dict | None = None) -> float:
    """100 * sum(weight * component); unrounded, within [0, 100] for valid weights."""
    weights = load_risk_config(config)["scoring_weights"]
    return float(np.clip(100.0 * sum(weights[k] * components[k] for k in COMPONENTS), 0.0, 100.0))


def component_breakdown(components: dict[str, float], config: dict | None = None) -> dict[str, RiskComponent]:
    """User-facing, auditable view: value, configured weight and points contributed."""
    weights = load_risk_config(config)["scoring_weights"]
    return {k: RiskComponent(value=round(components[k], 4), weight=float(weights[k]),
                             contribution=round(100.0 * weights[k] * components[k], 2))
            for k in COMPONENTS}


def compute_risk_score(projected: pd.DataFrame, reserve: float, breach: dict,
                       config: dict | None = None) -> float:
    """Weighted score (unrounded) for an already validated forecast."""
    cfg = load_risk_config(config)
    return weighted_score(compute_components(projected, reserve, breach, cfg), cfg)
