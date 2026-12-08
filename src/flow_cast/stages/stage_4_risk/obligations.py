"""Scheduled bills inside the forecast window, from real schedule data only.

The bills come from the same schedule projection Stage 3 uses (`project_schedule`), so they are
exactly the bills behind Stage 3's `scheduled_outflow`. Nothing is invented: with no schedule,
only the Stage 3 `scheduled_outflow` amounts are used (without a description); with neither,
no obligation is reported.
"""
import pandas as pd

from flow_cast.data.schemas import SCHEDULE_BILL
from flow_cast.stages.stage_3_forecasting.scheduled_cashflow import project_schedule
from flow_cast.stages.stage_4_risk.schemas import ScheduledObligation


def bills_in_window(projected: pd.DataFrame, user_id: str, schedule: pd.DataFrame | None) -> pd.DataFrame:
    """Columns date, amount, description: the user's scheduled bills within the forecast dates."""
    start, end = projected["date"].iloc[0], projected["date"].iloc[-1]
    if schedule is not None and not schedule.empty:
        user = schedule[schedule["user_id"] == user_id]
        if not user.empty:
            full = project_schedule(user, end)
            bills = full[(full["schedule_type"] == SCHEDULE_BILL)
                         & full["scheduled_date"].between(start, end)]
            return (bills.rename(columns={"scheduled_date": "date", "expected_amount": "amount"})
                    [["date", "amount", "description"]].sort_values("date").reset_index(drop=True))
    if "scheduled_outflow" in projected.columns:
        rows = projected[projected["scheduled_outflow"] > 0]
        return pd.DataFrame({"date": rows["date"], "amount": rows["scheduled_outflow"],
                             "description": None}).reset_index(drop=True)
    return pd.DataFrame(columns=["date", "amount", "description"])


def relevant_obligation(bills: pd.DataFrame, reference_date: str | None) -> ScheduledObligation | None:
    """The largest bill due on or before `reference_date` (the first breach, or the lowest point).

    A bill paid before that day lowers the balance the user reaches on it, so it contributes to
    the decline. Ties go to the earliest bill.
    """
    if bills.empty or reference_date is None:
        return None
    before = bills[bills["date"] <= pd.Timestamp(reference_date)]
    if before.empty:
        return None
    top = before.sort_values(["amount", "date"], ascending=[False, True]).iloc[0]
    description = top["description"] if isinstance(top["description"], str) else None
    return ScheduledObligation(date=pd.Timestamp(top["date"]).strftime("%Y-%m-%d"),
                               amount=round(float(top["amount"]), 2), description=description)
