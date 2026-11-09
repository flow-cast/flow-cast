import pandas as pd

from flow_cast.common.paths import load_config


def required_reserve(profile_reserve: float | None, config: dict | None = None) -> float:
    cfg = config or load_config("risk_config")
    if profile_reserve is None or pd.isna(profile_reserve):
        return float(cfg["default_minimum_reserve"])
    return float(profile_reserve)


def check_reserve(projected_balance: pd.Series, reserve: float) -> dict:
    """Is the *lowest* point of the projected path still at or above the reserve?"""
    minimum = float(projected_balance.min())
    return {"minimum_projected_balance": round(minimum, 2), "reserve_maintained": minimum >= reserve,
            "headroom": round(minimum - reserve, 2)}
