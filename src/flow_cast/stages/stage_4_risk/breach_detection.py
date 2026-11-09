import pandas as pd


def detect_breaches(projected: pd.DataFrame, reserve: float) -> dict:
    """Find every day the projected balance is below the reserve, even if it later recovers."""
    below = projected[projected["projected_balance"] < reserve]
    return {
        "breach_days": int(len(below)),
        "first_breach_date": below["date"].min().strftime("%Y-%m-%d") if len(below) else None,
        "max_shortfall": round(float((reserve - below["projected_balance"]).max()), 2) if len(below) else 0.0,
        "recovers_by_end": bool(len(below)) and projected["projected_balance"].iloc[-1] >= reserve,
    }
