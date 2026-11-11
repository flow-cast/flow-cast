from dataclasses import asdict, dataclass, field

import pandas as pd

SEVERITY_ORDER = {"alert": 0, "watch": 1, "info": 2}


@dataclass
class Insight:
    """One user-facing finding. Numbers live in `evidence`; `headline` is only wording."""
    type: str            # top_category | category_change | recurring_payment | anomaly |
                         # income_vs_spending | spending_trend | reserve_pressure
    severity: str        # info | watch | alert
    headline: str        # one plain sentence
    evidence: dict       # raw numbers behind the sentence ("Why we say this")
    why_it_matters: str
    action: str | None = None  # phrased as an option, not a command
    impact: float = 0.0        # dollar impact, used to break ties when ranking

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InsightsResult:
    user_id: str
    monthly_trend: pd.DataFrame
    category_changes: pd.DataFrame
    recurring_payments: pd.DataFrame
    anomalies: pd.DataFrame
    income_vs_spending: dict
    insights: list[str] = field(default_factory=list)     # top-N headlines (kept for the overview)
    cards: list[Insight] = field(default_factory=list)    # every insight, ranked
    period_comparisons: list[dict] = field(default_factory=list)  # 30/60/90-day windows
    reserve_pressure: dict | None = None
    analysis_period: dict | None = None  # history used for detection
    display_period: dict | None = None   # period the dashboard is showing
    disclaimer: str = ""
