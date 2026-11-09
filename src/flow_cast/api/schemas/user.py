from pydantic import BaseModel


class UserProfile(BaseModel):
    user_id: str
    monthly_income: float
    monthly_rent: float
    minimum_reserve: float
    opening_checking_balance: float
    currency: str


class UserList(BaseModel):
    users: list[str]
