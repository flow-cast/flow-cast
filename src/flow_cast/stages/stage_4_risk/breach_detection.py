"""Reserve breaches over the *whole* projected path, not only the ending balance.

Boundary convention: a day is a breach when projected_balance < reserve (strictly). A balance
exactly equal to the reserve keeps the reserve. A balance is negative when it is < 0.
"""
import pandas as pd

from flow_cast.stages.stage_4_risk.schemas import BreachPeriod


def _day(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def breach_periods(projected: pd.DataFrame, reserve: float) -> list[BreachPeriod]:
    """Every run of consecutive days below the reserve, with its depth and recovery day."""
    below = (projected["projected_balance"] < reserve).to_numpy()
    periods, start = [], None
    for i, flag in enumerate(list(below) + [False]):          # sentinel closes a final run
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            run = projected.iloc[start:i]
            lowest = float(run["projected_balance"].min())
            periods.append(BreachPeriod(
                start_date=_day(run["date"].iloc[0]), end_date=_day(run["date"].iloc[-1]),
                days=i - start, lowest_balance=round(lowest, 2),
                max_shortfall=round(reserve - lowest, 2),
                recovery_date=_day(projected["date"].iloc[i]) if i < len(projected) else None,
            ))
            start = None
    return periods


def detect_breaches(projected: pd.DataFrame, reserve: float) -> dict:
    """Find every day the projected balance is below the reserve, even if it later recovers.

    `projected` must already be validated (see input_validation.prepare_forecast).
    """
    balance = projected["projected_balance"]
    periods = breach_periods(projected, reserve)
    breach_days = sum(p.days for p in periods)        # total days, not number of periods
    negative = balance < 0
    last = periods[-1] if periods else None
    return {
        "breach_days": int(breach_days),
        "first_breach_date": periods[0].start_date if periods else None,
        # Unrounded so the score does not depend on display rounding.
        "max_shortfall": float(max(reserve - balance.min(), 0.0)) if periods else 0.0,
        # Recovered = breached at some point and the path ends at/above the reserve.
        "recovers_by_end": bool(periods) and last.recovery_date is not None,
        "recovery_date": last.recovery_date if last else None,
        "periods": periods,
        "negative_balance": bool(negative.any()),
        "first_negative_date": _day(projected.loc[negative, "date"].iloc[0]) if negative.any() else None,
        # Set by the service, which knows the current balance: already below the reserve today.
        "below_at_start": False,
    }
