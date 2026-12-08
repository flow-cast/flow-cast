"""Explanation text built only from computed values (no fixed text unrelated to the numbers).

Covers: no breach (A), temporary breach (B), persistent breach (C), negative balance and the
CRITICAL override (D), several breach periods (E) and a real scheduled bill (F).
"""
from flow_cast.stages.stage_4_risk.schemas import ScheduledObligation


def money(value: float) -> str:
    """$1,234 / -$56 (whole dollars, for reading; exact values are in the structured fields)."""
    return f"-${abs(value):,.0f}" if value < 0 else f"${value:,.0f}"


def _days(n: int) -> str:
    return f"{n} day" if n == 1 else f"{n} days"


def describe_obligation(ob: ScheduledObligation) -> str:
    name = f"scheduled {ob.description}" if ob.description else "scheduled payment"
    return f"a {name} of {money(ob.amount)} due on {ob.date}"


def explain(status: str, reserve: float, minimum: float, min_date: str, breach: dict, horizon: int,
            score: float | None = None, override_applied: bool = False,
            obligation: ScheduledObligation | None = None, end_date: str | None = None,
            current_balance: float | None = None) -> str:
    """One paragraph explaining the status. Positional arguments match the v0.1 signature."""
    level = status.lower()
    periods = breach.get("periods", [])
    if breach["breach_days"] == 0:                                           # Situation A
        text = (f"Risk is {level}: the projected balance stays above the required reserve of "
                f"{money(reserve)} for all {horizon} forecast days (lowest point {money(minimum)} on "
                f"{min_date}, {money(minimum - reserve)} above the reserve).")
        if obligation and status != "LOW":
            text += f" Your lowest point follows {describe_obligation(obligation)}."
        return text

    # `below_at_start`: the current (real) balance is already below the reserve.
    if breach.get("below_at_start") and current_balance is not None:
        text = (f"Risk is {level} because your current balance of {money(current_balance)} is already "
                f"below the required reserve of {money(reserve)}. The projected balance reaches its "
                f"lowest point of ")
    else:
        text = (f"Risk is {level} because the projected balance falls below the required reserve of "
                f"{money(reserve)} on {breach['first_breach_date']}. It reaches its lowest point of ")
    text += (f"{money(minimum)} on {min_date} ({money(breach['max_shortfall'])} short) and is below "
             f"the reserve on {breach['breach_days']} of the next {horizon} days")
    if len(periods) > 1:                                                     # Situation E
        spans = ", ".join(f"{p.start_date} to {p.end_date}" if p.days > 1 else p.start_date
                          for p in periods)
        text += f", across {len(periods)} separate periods ({spans})"
    if breach["recovers_by_end"]:                                            # Situation B
        text += f". It is expected to recover above the reserve on {breach['recovery_date']}."
    else:                                                                    # Situation C
        through = f" ({end_date})" if end_date else ""
        text += f". It does not recover before the end of the {horizon}-day forecast{through}."

    if breach.get("negative_balance"):                                       # Situation D
        text += f" The forecast includes a negative balance, first on {breach['first_negative_date']}"
        if override_applied:
            text += (f"; under the negative-balance rule the status is CRITICAL even though the "
                     f"weighted score alone is {score:.1f}.")
        else:
            text += "."
    if obligation:                                                           # Situation F
        bill = describe_obligation(obligation)
        text += f" {bill[0].upper()}{bill[1:]} contributes to the projected decline."
    return text
