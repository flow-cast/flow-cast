"""Recommendations derived from calculated conditions only."""
import pandas as pd


def recommend(projected: pd.DataFrame, reserve: float, breach: dict, status: str) -> list[str]:
    if breach["breach_days"] == 0:
        return ["No action needed: projected cash stays above your reserve."] if status == "LOW" else [
            "Your balance stays above the reserve but gets close to it; keep discretionary spending in check."
        ]
    recs = [
        f"Reduce or delay about ${breach['max_shortfall']:,.0f} of spending before "
        f"{breach['first_breach_date']} to keep the reserve intact.",
    ]
    big_bills = projected[projected["scheduled_outflow"] > 0]
    if len(big_bills):
        nxt = big_bills.iloc[0]
        recs.append(f"A scheduled bill of ${nxt['scheduled_outflow']:,.0f} is due {nxt['date']:%Y-%m-%d}; "
                    f"consider moving savings into checking ahead of it.")
    if breach["recovers_by_end"]:
        recs.append("The shortfall is temporary: it recovers when scheduled income arrives later in the period.")
    return recs
