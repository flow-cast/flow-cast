from pydantic import BaseModel


class InsightsResponse(BaseModel):
    user_id: str
    insights: list[str]
    income_vs_spending: dict
    monthly_trend: list[dict]
    recurring_payments: list[dict]
    anomalies: list[dict]
