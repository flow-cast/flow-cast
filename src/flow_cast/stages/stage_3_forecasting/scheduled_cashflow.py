"""Known future income and bills from the schedule.

The schedule is the only source of scheduled flows in the forecast: the ML model
predicts the *variable* remainder (actual net minus scheduled net), so a scheduled
payroll or rent payment is never counted twice.
"""
import calendar

import pandas as pd

from flow_cast.data.schemas import SCHEDULE_BILL, SCHEDULE_INCOME

# An item is treated as still recurring only if it appears at least twice and its last
# occurrence is within this many days of the end of the user's schedule.
MIN_OCCURRENCES = 2
ACTIVE_WITHIN_DAYS = 45


def project_schedule(schedule: pd.DataFrame, through_date) -> pd.DataFrame:
    """Extend each active monthly item past its last scheduled date up to `through_date`."""
    through = pd.Timestamp(through_date)
    if schedule.empty:
        return schedule
    user_end = schedule.groupby("user_id")["scheduled_date"].max()
    extra = []
    for (user, kind, desc), g in schedule.groupby(["user_id", "schedule_type", "description"]):
        g = g.sort_values("scheduled_date")
        amount = g["expected_amount"].iloc[-1]
        last = g["scheduled_date"].iloc[-1]
        if len(g) < MIN_OCCURRENCES or (user_end[user] - last).days > ACTIVE_WITHIN_DAYS:
            continue
        day = int(g["scheduled_date"].dt.day.mode().iloc[0])
        month = last.to_period("M") + 1
        while True:
            date = pd.Timestamp(year=month.year, month=month.month,
                                day=min(day, calendar.monthrange(month.year, month.month)[1]))
            if date > through:
                break
            extra.append({"user_id": user, "schedule_type": kind, "description": desc,
                          "scheduled_date": date, "expected_amount": amount})
            month += 1
    return pd.concat([schedule, pd.DataFrame(extra)], ignore_index=True) if extra else schedule


def build_scheduled_daily(schedule: pd.DataFrame, through_date) -> pd.DataFrame:
    """Daily scheduled_inflow / scheduled_outflow per user (only dates that have an event)."""
    full = project_schedule(schedule, through_date)
    if full.empty:   # e.g. an uploaded file with no recurring income or rent
        return pd.DataFrame({"user_id": pd.Series(dtype=object),
                             "date": pd.Series(dtype="datetime64[ns]"),
                             "scheduled_inflow": pd.Series(dtype=float),
                             "scheduled_outflow": pd.Series(dtype=float)})
    pivot = full.pivot_table(
        index=["user_id", "scheduled_date"], columns="schedule_type",
        values="expected_amount", aggfunc="sum", fill_value=0.0,
    ).reindex(columns=[SCHEDULE_INCOME, SCHEDULE_BILL], fill_value=0.0)
    pivot.columns = ["scheduled_inflow", "scheduled_outflow"]
    return pivot.reset_index().rename(columns={"scheduled_date": "date"})
