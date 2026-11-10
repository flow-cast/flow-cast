from pydantic import BaseModel


class CategorySpending(BaseModel):
    category: str
    total: float
    transaction_count: int
    share: float
    percentage: float


class TopCategory(BaseModel):
    name: str
    amount: float
    percentage: float


class CategorizationResponse(BaseModel):
    user_id: str
    period: dict | None = None
    summary: dict
    top_category: TopCategory | None = None
    categories: list[CategorySpending]
    model_metrics: dict | None = None  # None when no ML model was trained
