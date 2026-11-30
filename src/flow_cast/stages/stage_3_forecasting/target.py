"""Target construction: separate scheduled cashflow from variable cashflow.

    scheduled_net         = scheduled_inflow - scheduled_outflow
    variable_net_cashflow = actual net cashflow - scheduled_net      (the ML target)

and therefore  forecasted_net = scheduled_net + predicted_variable_net.
"""
import pandas as pd

TARGET = "variable_net_cashflow"
SCHEDULED_COLUMNS = ["scheduled_inflow", "scheduled_outflow"]


def add_target(daily: pd.DataFrame, scheduled_daily: pd.DataFrame) -> pd.DataFrame:
    """Join the schedule to the daily frame. The target is NaN where net_cashflow is unknown."""
    out = daily.merge(scheduled_daily, on=["user_id", "date"], how="left", validate="one_to_one")
    out[SCHEDULED_COLUMNS] = out[SCHEDULED_COLUMNS].fillna(0.0)
    out["scheduled_net"] = out["scheduled_inflow"] - out["scheduled_outflow"]
    out[TARGET] = out["net_cashflow"] - out["scheduled_net"]
    return out
