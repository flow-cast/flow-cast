from dataclasses import dataclass, field


@dataclass
class RiskResult:
    user_id: str
    status: str
    score: float
    required_reserve: float
    minimum_projected_balance: float
    minimum_balance_date: str
    reserve_breached: bool
    breach_days: int
    first_breach_date: str | None
    max_shortfall: float
    explanation: str
    recommendations: list[str] = field(default_factory=list)
