"""Stage 4 result types. Every field is JSON-serialisable (dates are YYYY-MM-DD strings).

The first block of RiskResult fields is the original v0.1 contract and is unchanged; the
fields after it were added for the full Stage 4 assessment.
"""
from dataclasses import dataclass, field


@dataclass
class RiskComponent:
    """One term of the score: value in [0, 1], its configured weight, and 100 * weight * value."""
    value: float
    weight: float
    contribution: float


@dataclass
class BreachPeriod:
    """A run of consecutive forecast days with projected balance below the reserve."""
    start_date: str
    end_date: str
    days: int
    lowest_balance: float
    max_shortfall: float
    recovery_date: str | None     # first day back at/above the reserve; None if not within horizon


@dataclass
class ScheduledObligation:
    """A real scheduled bill from the user's schedule (never invented)."""
    date: str
    amount: float
    description: str | None       # None when only the Stage 3 scheduled_outflow amount is known


@dataclass
class RiskResult:
    # --- v0.1 contract (unchanged) ---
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
    # --- full Stage 4 assessment ---
    forecast_horizon_days: int = 0
    score_status: str = ""                    # status from the score alone, before the override
    negative_balance: bool = False
    first_negative_date: str | None = None
    negative_balance_override_applied: bool = False
    recovery_expected: bool = False
    recovery_date: str | None = None
    breach_periods: list[BreachPeriod] = field(default_factory=list)
    components: dict[str, RiskComponent] = field(default_factory=dict)
    upcoming_obligation: ScheduledObligation | None = None
    reserve_source: str = "profile"           # "profile" or "config_default"
    warnings: list[str] = field(default_factory=list)
