import io
from dataclasses import asdict

import pandas as pd
from fastapi import APIRouter, File, Form, UploadFile

from flow_cast.api.dependencies import get_pipeline
from flow_cast.api.routes.forecasting import forecast_response
from flow_cast.api.schemas.common import ErrorResponse
from flow_cast.api.schemas.risk import RiskResponse
from flow_cast.api.schemas.upload import UploadForecastResponse
from flow_cast.common.exceptions import DataValidationError
from flow_cast.common.paths import load_config, project_path
from flow_cast.data.validator import validate_dataset
from flow_cast.pipeline.upload_pipeline import UploadOptions, run_upload

router = APIRouter(prefix="/upload", tags=["upload"])
ERRORS = {code: {"model": ErrorResponse} for code in (400, 422, 500)}


@router.post("/transactions")
async def upload_transactions(file: UploadFile = File(...)) -> dict:
    """Validate a CSV in the exact training schema and stage it under data/interim/ (raw data is
    untouched). To forecast a new user from a CSV, use POST /upload/forecast instead."""
    try:
        df = pd.read_csv(io.BytesIO(await file.read()), parse_dates=["transaction_date"])
    except Exception as exc:
        raise DataValidationError(f"Could not read CSV: {exc}") from exc
    warnings = validate_dataset(df, "transactions")
    out_dir = project_path(load_config("data_config")["paths"]["interim_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "uploaded_transactions.csv", index=False)
    return {"rows": len(df), "users": sorted(df["user_id"].unique().tolist()), "warnings": warnings}


@router.post("/forecast", response_model=UploadForecastResponse, responses=ERRORS)
def forecast_uploaded_csv(
    file: UploadFile = File(..., description="Transactions CSV (format: docs/upload_format.md)"),
    forecast_days: int = Form(30, ge=1, le=30),
    current_balance: float | None = Form(
        None, description="Today's checking balance. Required if the file has no balance column"),
    minimum_reserve: float | None = Form(None, ge=0, description="Default: risk_config value"),
    monthly_income: float | None = Form(None, ge=0, description="Default: derived from the file"),
    monthly_rent: float | None = Form(None, ge=0, description="Default: derived from the file"),
    user_id: str | None = Form(None, description="Only needed if the file holds several users"),
    backtest: bool = Form(True, description="Also hide the last forecast_days days and score "
                                            "the model against what really happened"),
) -> UploadForecastResponse:
    """Forecast a NEW user from an uploaded CSV with the trained model (no retraining).
    Nothing is written to disk."""
    stages = get_pipeline().stages   # reuse the model loaded at startup
    options = UploadOptions(user_id=user_id or None, current_balance=current_balance,
                            minimum_reserve=minimum_reserve, monthly_income=monthly_income,
                            monthly_rent=monthly_rent, forecast_days=forecast_days,
                            backtest=backtest)
    result = run_upload(file.file.read(), options, stages, filename=file.filename)
    ctx = result.context
    top_n = load_config("insights_config")["top_n_categories"]
    return UploadForecastResponse(
        upload={**asdict(result.report), "user_id": result.report.user_id},
        profile_used=result.profile_used,
        assumptions=result.assumptions,
        schedule_detected=result.schedule_detected,
        forecast=forecast_response(result.forecast, result.model_metadata),
        risk=RiskResponse(**asdict(ctx.risk)),
        spending_summary=ctx.categorized.summary,
        top_categories=ctx.categorized.category_spending.head(top_n).to_dict("records"),
        key_insights=ctx.insights.insights[:5],
        backtest=result.backtest or None,
    )
