"""Load and validate configs/risk_config.yaml.

Every Stage 4 function receives the validated dict, so no weight, threshold or rule is ever
hard-coded in the scoring code. Invalid configuration raises ConfigError on load instead of
producing a silently wrong score.
"""
import math
from itertools import pairwise

from flow_cast.common.constants import RISK_STATUSES
from flow_cast.common.exceptions import ConfigError
from flow_cast.common.paths import load_config

COMPONENTS = ("shortfall", "duration", "proximity", "volatility")
VOLATILITY_BASES = ("projected_balance", "net_cashflow")
WEIGHT_SUM_TOLERANCE = 1e-6


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require(cfg: dict, key: str):
    if key not in cfg:
        raise ConfigError(f"risk_config: missing required key '{key}'")
    return cfg[key]


def _validate_weights(weights) -> None:
    if not isinstance(weights, dict) or set(weights) != set(COMPONENTS):
        raise ConfigError(f"risk_config: scoring_weights must have exactly the keys {list(COMPONENTS)}")
    for name, value in weights.items():
        if not _is_number(value) or value < 0:
            raise ConfigError(f"risk_config: scoring weight '{name}' must be a non-negative number")
    total = sum(weights.values())
    if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        raise ConfigError(f"risk_config: scoring_weights must sum to 1 (got {total})")


def _validate_thresholds(thresholds) -> None:
    if not isinstance(thresholds, dict) or set(thresholds) != set(RISK_STATUSES):
        raise ConfigError(f"risk_config: status_thresholds must have exactly the keys {list(RISK_STATUSES)}")
    values = [thresholds[s] for s in RISK_STATUSES]     # LOW, MEDIUM, HIGH, CRITICAL
    if not all(_is_number(v) for v in values):
        raise ConfigError("risk_config: status thresholds must be numbers")
    if values[0] != 0:
        raise ConfigError("risk_config: the LOW threshold must be 0 so every score has a status")
    if any(b <= a for a, b in pairwise(values)) or values[-1] > 100:
        raise ConfigError("risk_config: thresholds must increase strictly LOW < MEDIUM < HIGH < CRITICAL <= 100")


def validate_risk_config(cfg: dict) -> dict:
    """Return `cfg` unchanged if it is valid, otherwise raise ConfigError."""
    if not isinstance(cfg, dict):
        raise ConfigError("risk_config must be a mapping")
    _validate_weights(_require(cfg, "scoring_weights"))
    _validate_thresholds(_require(cfg, "status_thresholds"))

    if not isinstance(_require(cfg, "critical_if_balance_negative"), bool):
        raise ConfigError("risk_config: critical_if_balance_negative must be true or false")
    for key in ("proximity_headroom_multiple", "reserve_normalization_floor"):
        value = _require(cfg, key)
        if not _is_number(value) or value <= 0:
            raise ConfigError(f"risk_config: {key} must be a positive number")
    if _require(cfg, "volatility_basis") not in VOLATILITY_BASES:
        raise ConfigError(f"risk_config: volatility_basis must be one of {list(VOLATILITY_BASES)}")
    decimals = _require(cfg, "score_decimals")
    if not isinstance(decimals, int) or isinstance(decimals, bool) or decimals < 0:
        raise ConfigError("risk_config: score_decimals must be a non-negative integer")

    default = _require(cfg, "default_minimum_reserve")
    if default is not None and (not _is_number(default) or default < 0):
        raise ConfigError("risk_config: default_minimum_reserve must be null or a non-negative number")
    return cfg


def load_risk_config(config: dict | None = None) -> dict:
    """Validated risk config: `config` if given (tests, tuning), else configs/risk_config.yaml."""
    return validate_risk_config(config if config is not None else load_config("risk_config"))
