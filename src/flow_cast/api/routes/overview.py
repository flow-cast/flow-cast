from fastapi import APIRouter

from flow_cast.api.dependencies import get_context
from flow_cast.api.schemas.overview import OverviewResponse, OverviewRisk
from flow_cast.common.paths import load_config

router = APIRouter(prefix="/overview", tags=["overview"])


@router.get("/{user_id}", response_model=OverviewResponse)
def get_overview(user_id: str) -> OverviewResponse:
    ctx = get_context(user_id)
    top_n = load_config("insights_config")["top_n_categories"]
    risk = ctx.risk
    return OverviewResponse(
        user_id=user_id,
        current_balance=ctx.current_balance,
        spending_summary=ctx.categorized.summary,
        top_categories=ctx.categorized.category_spending.head(top_n).to_dict("records"),
        key_insights=ctx.insights.insights[:5],
        forecast=ctx.forecast.summary,
        risk=OverviewRisk(status=risk.status, score=risk.score, reserve_breached=risk.reserve_breached,
                          explanation=risk.explanation, recommendations=risk.recommendations),
    )
