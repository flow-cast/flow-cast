from dataclasses import dataclass

import pandas as pd


@dataclass
class ForecastResult:
    user_id: str
    current_balance: float
    daily: pd.DataFrame   # date, inflow, outflow, net_cashflow, projected_balance, + components
    summary: dict         # horizon_days, expected_inflow, ..., minimum_projected_balance, ...
    model_used: str       # name of the model or baseline that produced the forecast
