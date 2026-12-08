"""Recommendations derived from calculated conditions only.

Each recommendation is tied to a computed fact (shortfall, breach date, negative balance, a real
scheduled bill, scheduled income on the recovery day). They are options, never guarantees, and a
specific payment is named only when it comes from the user's schedule.
"""
import pandas as pd

from flow_cast.stages.stage_4_risk.explanations import describe_obligation, money
from flow_cast.stages.stage_4_risk.schemas import ScheduledObligation


def _income_on(projected: pd.DataFrame, date: str | None) -> float:
    """Scheduled income arriving on `date` (0 when unknown)."""
    if date is None or "scheduled_inflow" not in projected.columns:
        return 0.0
    return float(projected.loc[projected["date"] == pd.Timestamp(date), "scheduled_inflow"].sum())


def recommend(projected: pd.DataFrame, reserve: float, breach: dict, status: str,
              obligation: ScheduledObligation | None = None) -> list[str]:
    horizon = len(projected)
    minimum = float(projected["projected_balance"].min())
    if breach["breach_days"] == 0:
        if status == "LOW":
            return [(f"No action needed: the projected balance stays above your {money(reserve)} "
                     f"reserve for the next {horizon} days.")]
        min_date = projected.loc[projected["projected_balance"].idxmin(), "date"].strftime("%Y-%m-%d")
        recs = [(f"Your balance stays above the reserve but only by {money(minimum - reserve)} at "
                 f"its lowest point on {min_date}; review discretionary spending before then.")]
        if obligation:
            recs.append(f"Check that funds are set aside for {describe_obligation(obligation)}.")
        return recs

    recs = []
    if breach.get("negative_balance"):
        recs.append(f"The forecast goes below $0 on {breach['first_negative_date']}: arrange additional "
                    f"available funds before then to avoid an overdraft.")
    if breach.get("below_at_start"):
        recs.append(f"Your balance is already below the reserve; about {money(breach['max_shortfall'])} "
                    f"in added funds or reduced spending would be needed to restore it at the lowest "
                    f"projected point.")
    else:
        recs.append(f"Reduce or delay about {money(breach['max_shortfall'])} of spending before "
                    f"{breach['first_breach_date']}, or keep that much extra available, to keep the "
                    f"reserve intact.")
    if obligation:
        recs.append(f"Review {describe_obligation(obligation)}; make sure funds are available for it.")
    if breach["recovers_by_end"]:
        income = _income_on(projected, breach["recovery_date"])
        reason = f" when scheduled income of {money(income)} arrives" if income > 0 else ""
        recs.append(f"The shortfall is expected to be temporary: the balance returns above the "
                    f"reserve on {breach['recovery_date']}{reason}. Plan for the gap until then.")
    else:
        recs.append(f"The balance is not projected to recover within {horizon} days; review recurring "
                    f"spending commitments or income timing for a longer-term fix.")
    if len(breach.get("periods", [])) > 1:
        recs.append(f"The balance dips below the reserve {len(breach['periods'])} separate times; "
                    f"consider keeping a larger buffer rather than covering each dip separately.")
    return recs
