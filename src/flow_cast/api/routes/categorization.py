from fastapi import APIRouter

from flow_cast.api.dependencies import get_context
from flow_cast.api.schemas.categorization import CategorizationResponse

router = APIRouter(prefix="/categorization", tags=["stage 1: categorization"])


@router.get("/{user_id}", response_model=CategorizationResponse)
def get_categorization(user_id: str) -> CategorizationResponse:
    res = get_context(user_id).categorized
    return CategorizationResponse(
        user_id=user_id,
        period=res.period,
        summary=res.summary,
        top_category=res.top_category,
        categories=res.category_spending.to_dict("records"),
        model_metrics=res.model_metrics,
    )
