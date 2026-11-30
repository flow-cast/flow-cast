from pydantic import BaseModel, ConfigDict, Field


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    user_id: str = Field(min_length=1)
    forecast_days: int = Field(30, ge=1, le=30, strict=True)


class ForecastModelInfo(BaseModel):
    name: str
    target: str
    trained_at: str | None = None
    data_through: str | None = None


class ForecastDay(BaseModel):
    date: str
    scheduled_inflow: float
    scheduled_outflow: float
    predicted_variable_net: float
    forecasted_inflow: float
    forecasted_outflow: float
    expected_outflow: float = Field(description="Scheduled and recurring scheduled expenses only")
    forecasted_net_cashflow: float
    projected_balance: float


class ForecastSummary(BaseModel):
    horizon_days: int
    current_balance: float
    total_inflow: float
    total_outflow: float
    expected_outflow: float
    net_cashflow: float
    minimum_projected_balance: float
    minimum_balance_date: str
    ending_projected_balance: float


class ForecastResponse(BaseModel):
    user_id: str
    forecast_horizon_days: int
    current_balance: float
    model: ForecastModelInfo
    summary: ForecastSummary
    daily_forecast: list[ForecastDay]


class ForecastMetricsResponse(BaseModel):
    selected_model: str
    best_baseline: str
    selected_beats_best_baseline: bool
    improvement_mae_pct: float
    improvement_rmse_pct: float
    improvement_vs_best_required_baseline_mae_pct: float
    relative_score_definition: str
    split: dict
    metrics: dict[str, dict[str, float]]
