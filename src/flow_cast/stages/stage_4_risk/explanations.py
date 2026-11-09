def explain(status: str, reserve: float, minimum: float, min_date: str, breach: dict, horizon: int) -> str:
    if breach["breach_days"] == 0:
        return (f"Risk is {status.lower()}: the projected balance stays above the required reserve of "
                f"${reserve:,.0f} for the next {horizon} days (lowest point ${minimum:,.0f} on {min_date}).")
    tail = "and recovers before the end of the period" if breach["recovers_by_end"] else "and does not recover"
    return (f"Risk is {status.lower()} because the projected balance falls below the required reserve of "
            f"${reserve:,.0f} on {breach['breach_days']} of the next {horizon} days, first on "
            f"{breach['first_breach_date']}, reaching ${minimum:,.0f} on {min_date} "
            f"(${breach['max_shortfall']:,.0f} short) {tail}.")
