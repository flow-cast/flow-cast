"""Resolve and validate the user's minimum reserve (`user_profiles.minimum_reserve`)."""
import math

import pandas as pd

from flow_cast.common.exceptions import DataValidationError
from flow_cast.stages.stage_4_risk.config import load_risk_config


def resolve_reserve(profile_reserve, config: dict | None = None) -> tuple[float, str, list[str]]:
    """Return (reserve, source, warnings).

    - Missing reserve: the configured `default_minimum_reserve` is used and reported as a
      warning (source "config_default"); if that default is null, DataValidationError.
    - Non-numeric, infinite or negative reserve: DataValidationError.
    - Zero reserve: valid (the user keeps no buffer). A breach then means a negative balance,
      and reserve-relative terms use `reserve_normalization_floor`; reported as a warning.
    """
    cfg = load_risk_config(config)
    if profile_reserve is None or (pd.api.types.is_scalar(profile_reserve) and pd.isna(profile_reserve)):
        default = cfg["default_minimum_reserve"]
        if default is None:
            raise DataValidationError("The user profile has no minimum_reserve; risk cannot be assessed")
        warning = (f"No minimum reserve in the user profile; the configured default of "
                   f"${float(default):,.0f} was used.")
        return float(default), "config_default", [warning]
    try:
        reserve = float(profile_reserve)
    except (TypeError, ValueError):
        raise DataValidationError(f"minimum_reserve must be a number, got {profile_reserve!r}") from None
    if not math.isfinite(reserve):
        raise DataValidationError("minimum_reserve must be finite")
    if reserve < 0:
        raise DataValidationError("minimum_reserve cannot be negative")
    warnings = []
    if reserve == 0:
        warnings.append("Minimum reserve is $0: only a negative balance counts as a reserve breach.")
    return reserve, "profile", warnings


def required_reserve(profile_reserve: float | None, config: dict | None = None) -> float:
    """The reserve used for scoring (kept for backward compatibility)."""
    return resolve_reserve(profile_reserve, config)[0]


def check_reserve(projected_balance: pd.Series, reserve: float) -> dict:
    """Is the *lowest* point of the projected path still at or above the reserve?"""
    minimum = float(projected_balance.min())
    return {"minimum_projected_balance": round(minimum, 2), "reserve_maintained": minimum >= reserve,
            "headroom": round(minimum - reserve, 2)}
