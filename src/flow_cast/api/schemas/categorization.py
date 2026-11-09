from pydantic import BaseModel


class CategorySpending(BaseModel):
    category: str
    total: float
    share: float
    transaction_count: int


class CategorizationResponse(BaseModel):
    user_id: str
    summary: dict
    categories: list[CategorySpending]
