from pydantic import BaseModel

from flow_cast.api.schemas.forecasting import ForecastSummary


class OverviewRisk(BaseModel):
    status: str
    score: float
    reserve_breached: bool
    explanation: str
    recommendations: list[str]


class OverviewResponse(BaseModel):
    user_id: str
    current_balance: float
    spending_summary: dict
    top_categories: list[dict]
    key_insights: list[str]
    forecast: ForecastSummary
    risk: OverviewRisk
