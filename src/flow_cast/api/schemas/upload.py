from pydantic import BaseModel, Field

from flow_cast.api.schemas.forecasting import ForecastResponse
from flow_cast.api.schemas.risk import RiskResponse


class UploadSummary(BaseModel):
    filename: str | None
    user_id: str
    rows_received: int
    rows_used: int
    rows_dropped: dict[str, int] = Field(description="reason -> number of rows")
    columns_mapped: dict[str, str] = Field(description="schema column -> column in your file")
    start_date: str
    end_date: str
    history_days: int
    inferred: list[str] = Field(description="values derived because the file did not contain them")
    warnings: list[str]


class ProfileUsed(BaseModel):
    monthly_income: float
    monthly_rent: float
    minimum_reserve: float
    current_balance: float


class ScheduleItem(BaseModel):
    description: str
    schedule_type: str
    cadence: str = Field(description="weekly, biweekly or monthly")
    occurrences: int
    typical_day_of_month: int
    typical_amount: float
    last_amount: float
    last_date: str
    next_expected_date: str | None


class UploadForecastResponse(BaseModel):
    upload: UploadSummary
    profile_used: ProfileUsed
    assumptions: list[str]
    schedule_detected: list[ScheduleItem] = Field(
        description="recurring income and housing payments treated as known future cashflow")
    forecast: ForecastResponse
    risk: RiskResponse
    spending_summary: dict
    top_categories: list[dict]
    key_insights: list[str]
    backtest: dict | None = Field(
        None, description="holdout check: the last forecast_days days hidden, forecast and compared")
