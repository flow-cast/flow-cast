from pydantic import BaseModel


class InsightCard(BaseModel):
    type: str
    severity: str              # info | watch | alert
    headline: str
    evidence: dict             # numbers behind the headline ("Why we say this")
    why_it_matters: str
    action: str | None = None
    impact: float = 0.0


class InsightsResponse(BaseModel):
    user_id: str
    insights: list[str]                    # top headlines (unchanged field)
    income_vs_spending: dict
    monthly_trend: list[dict]
    recurring_payments: list[dict]
    anomalies: list[dict]
    # Added in Stage 2 rework; all optional so older clients keep working.
    cards: list[InsightCard] = []          # top-ranked insights
    more: list[InsightCard] = []           # the rest, for "See more"
    category_changes: list[dict] = []
    period_comparisons: list[dict] = []    # 30/60/90-day windows
    reserve_pressure: dict | None = None
    analysis_period: dict | None = None    # history used for detection
    display_period: dict | None = None     # period being shown
    disclaimer: str = ""
