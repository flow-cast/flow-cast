from fastapi import APIRouter

from flow_cast.api.dependencies import get_pipeline
from flow_cast.api.schemas.user import UserList, UserProfile

router = APIRouter(prefix="/users", tags=["users"])


@router.get("", response_model=UserList)
def list_users() -> UserList:
    return UserList(users=get_pipeline().user_ids())


@router.get("/{user_id}", response_model=UserProfile)
def get_user(user_id: str) -> UserProfile:
    p = get_pipeline().profile(user_id)
    return UserProfile(user_id=user_id, **{k: p[k] for k in (
        "monthly_income", "monthly_rent", "minimum_reserve", "opening_checking_balance", "currency")})
