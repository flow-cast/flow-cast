from fastapi import APIRouter

from flow_cast.api.dependencies import get_context
from flow_cast.api.schemas.insights import InsightsResponse

router = APIRouter(prefix="/insights", tags=["stage 2: insights"])


def _records(df) -> list[dict]:
    return df.astype(object).where(df.notna(), None).assign(**{
        c: df[c].dt.strftime("%Y-%m-%d") for c in df.columns if str(df[c].dtype).startswith("datetime")
    }).to_dict("records")


@router.get("/{user_id}", response_model=InsightsResponse)
def get_insights(user_id: str) -> InsightsResponse:
    res = get_context(user_id).insights
    return InsightsResponse(
        user_id=user_id, insights=res.insights, income_vs_spending=res.income_vs_spending,
        monthly_trend=_records(res.monthly_trend), recurring_payments=_records(res.recurring_payments),
        anomalies=_records(res.anomalies),
    )
