from dataclasses import asdict

from fastapi import APIRouter, Query

from flow_cast.api.dependencies import get_context, get_pipeline
from flow_cast.api.schemas.insights import InsightsResponse
from flow_cast.common.paths import load_config

router = APIRouter(prefix="/insights", tags=["stage 2: insights"])


def _records(df) -> list[dict]:
    return df.astype(object).where(df.notna(), None).assign(**{
        c: df[c].dt.strftime("%Y-%m-%d") for c in df.columns if str(df[c].dtype).startswith("datetime")
    }).to_dict("records")


@router.get("/{user_id}", response_model=InsightsResponse)
def get_insights(user_id: str, days: int | None = Query(None, ge=1, le=3650,
                 description="Show the last N days; detection still uses the full history")) -> InsightsResponse:
    # Default: the cached full-history run. With `days`, only Stages 1-2 are re-run.
    res = get_context(user_id).insights if days is None else get_pipeline().run_insights(user_id, days)
    top_n = load_config("insights_config")["ranking"]["top_n"]
    cards = [asdict(c) for c in res.cards]
    return InsightsResponse(
        user_id=user_id, insights=res.insights, income_vs_spending=res.income_vs_spending,
        monthly_trend=_records(res.monthly_trend), recurring_payments=_records(res.recurring_payments),
        anomalies=_records(res.anomalies),
        cards=cards[:top_n], more=cards[top_n:],
        category_changes=_records(res.category_changes),
        period_comparisons=res.period_comparisons,
        reserve_pressure=res.reserve_pressure,
        analysis_period=res.analysis_period, display_period=res.display_period,
        disclaimer=res.disclaimer,
    )
