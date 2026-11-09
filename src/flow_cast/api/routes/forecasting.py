from fastapi import APIRouter

from flow_cast.api.dependencies import get_context
from flow_cast.api.schemas.forecasting import ForecastResponse

router = APIRouter(prefix="/forecast", tags=["stage 3: forecast"])


@router.get("/{user_id}", response_model=ForecastResponse)
def get_forecast(user_id: str) -> ForecastResponse:
    fc = get_context(user_id).forecast
    daily = fc.daily.assign(date=fc.daily["date"].dt.strftime("%Y-%m-%d"))
    return ForecastResponse(
        user_id=user_id, model_used=fc.model_used, summary=fc.summary,
        daily=daily[["date", "inflow", "outflow", "net_cashflow", "projected_balance"]].to_dict("records"),
    )
