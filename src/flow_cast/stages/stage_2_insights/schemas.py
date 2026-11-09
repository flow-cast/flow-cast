from dataclasses import dataclass, field

import pandas as pd


@dataclass
class InsightsResult:
    user_id: str
    monthly_trend: pd.DataFrame
    category_changes: pd.DataFrame
    recurring_payments: pd.DataFrame
    anomalies: pd.DataFrame
    income_vs_spending: dict
    insights: list[str] = field(default_factory=list)
