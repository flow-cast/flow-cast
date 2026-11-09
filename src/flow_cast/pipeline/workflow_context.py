from dataclasses import dataclass
from typing import Any


@dataclass
class WorkflowContext:
    """State shared between stages so nothing is recomputed."""
    user_id: str
    transactions: Any = None
    categorized: Any = None           # CategorizationResult
    insights: Any = None              # InsightsResult
    forecast: Any = None              # ForecastResult (includes projected balance)
    risk: Any = None                  # RiskResult
    current_balance: float | None = None
    minimum_reserve: float | None = None
