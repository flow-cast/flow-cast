from pydantic import BaseModel, Field


class RiskComponentResponse(BaseModel):
    value: float = Field(description="Component value in [0, 1]")
    weight: float = Field(description="Configured weight (configs/risk_config.yaml)")
    contribution: float = Field(description="Score points: 100 * weight * value")


class BreachPeriodResponse(BaseModel):
    start_date: str
    end_date: str
    days: int
    lowest_balance: float
    max_shortfall: float
    recovery_date: str | None


class ScheduledObligationResponse(BaseModel):
    date: str
    amount: float
    description: str | None


class RiskResponse(BaseModel):
    # v0.1 fields (unchanged)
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
    recommendations: list[str]
    # Full Stage 4 assessment
    forecast_horizon_days: int
    score_status: str = Field(description="Status from the score alone, before the negative-balance override")
    negative_balance: bool
    first_negative_date: str | None
    negative_balance_override_applied: bool
    recovery_expected: bool
    recovery_date: str | None
    breach_periods: list[BreachPeriodResponse]
    components: dict[str, RiskComponentResponse]
    upcoming_obligation: ScheduledObligationResponse | None
    reserve_source: str = Field(description="'profile' or 'config_default'")
    warnings: list[str]
