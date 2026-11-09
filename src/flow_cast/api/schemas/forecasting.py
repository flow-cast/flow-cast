from pydantic import BaseModel


class ForecastDay(BaseModel):
    date: str
    inflow: float
    outflow: float
    net_cashflow: float
    projected_balance: float


class ForecastSummary(BaseModel):
    horizon_days: int
    current_balance: float
    expected_inflow: float
    expected_outflow: float
    net_cashflow: float
    minimum_projected_balance: float
    minimum_balance_date: str
    ending_projected_balance: float


class ForecastResponse(BaseModel):
    user_id: str
    model_used: str
    summary: ForecastSummary
    daily: list[ForecastDay]
