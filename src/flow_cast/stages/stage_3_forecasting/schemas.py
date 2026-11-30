from dataclasses import dataclass

import pandas as pd


@dataclass
class ForecastResult:
    user_id: str
    current_balance: float
    daily: pd.DataFrame   # date, scheduled_*, predicted_variable_net, forecasted_*, projected_balance
    summary: dict         # horizon_days, total_inflow, ..., minimum_projected_balance, ...
    model_used: str       # model class name, or "baseline:<name>"
