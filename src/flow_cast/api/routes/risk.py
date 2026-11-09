from dataclasses import asdict

from fastapi import APIRouter

from flow_cast.api.dependencies import get_context
from flow_cast.api.schemas.risk import RiskResponse

router = APIRouter(prefix="/risk", tags=["stage 4: risk"])


@router.get("/{user_id}", response_model=RiskResponse)
def get_risk(user_id: str) -> RiskResponse:
    return RiskResponse(**asdict(get_context(user_id).risk))
