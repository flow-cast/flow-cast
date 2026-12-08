from fastapi import APIRouter, Query

from flow_cast.api.dependencies import get_pipeline
from flow_cast.api.schemas.common import ErrorResponse
from flow_cast.api.schemas.forecasting import (
    ForecastMetricsResponse,
    ForecastModelInfo,
    ForecastRequest,
    ForecastResponse,
)
from flow_cast.common.exceptions import ModelNotFoundError
from flow_cast.common.paths import load_config, project_path
from flow_cast.common.utils import load_json
from flow_cast.stages.stage_3_forecasting.schemas import ForecastResult

ERRORS = {code: {"model": ErrorResponse} for code in (400, 404, 422, 500)}

router = APIRouter(prefix="/forecast", tags=["stage 3: forecast"], responses=ERRORS)


def forecast_response(result: ForecastResult, metadata: dict) -> ForecastResponse:
    """ForecastResult -> API response (shared with POST /upload/forecast)."""
    daily = result.daily.assign(date=result.daily["date"].dt.strftime("%Y-%m-%d"))
    return ForecastResponse(
        user_id=result.user_id,
        forecast_horizon_days=len(daily),
        current_balance=round(result.current_balance, 2),
        model=ForecastModelInfo(
            name=result.model_used,
            target=metadata["target"],
            trained_at=metadata["trained_at"],
            data_through=metadata["data_through"],
        ),
        summary=result.summary,
        daily_forecast=daily.to_dict("records"),
    )


def _forecast(user_id: str, forecast_days: int) -> ForecastResponse:
    pipeline = get_pipeline()
    result = pipeline.run_forecast(user_id, forecast_days)
    return forecast_response(result, pipeline.stages.stage3.metadata)


@router.post("", response_model=ForecastResponse)
def create_forecast(request: ForecastRequest) -> ForecastResponse:
    return _forecast(request.user_id, request.forecast_days)


# Declared before /{user_id} so "metrics" is not read as a user id.
@router.get("/metrics", response_model=ForecastMetricsResponse)
def get_metrics() -> ForecastMetricsResponse:
    path = project_path(load_config("model_config")["artifacts"]["metrics_path"])
    if not path.exists():
        raise ModelNotFoundError("No forecast metrics; run scripts/train_forecasting_model.py")
    return ForecastMetricsResponse(**load_json(path))


@router.get("/{user_id}", response_model=ForecastResponse)
def get_forecast(user_id: str, forecast_days: int = Query(30, ge=1, le=30)) -> ForecastResponse:
    return _forecast(user_id, forecast_days)
