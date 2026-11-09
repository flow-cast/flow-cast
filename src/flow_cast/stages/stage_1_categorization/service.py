"""Stage 1 orchestration: filter -> classify -> aggregate -> totals."""
import pandas as pd

from flow_cast.common.exceptions import UserNotFoundError
from flow_cast.stages.stage_1_categorization import filters
from flow_cast.stages.stage_1_categorization.category_aggregator import aggregate_by_category
from flow_cast.stages.stage_1_categorization.schemas import CategorizationResult
from flow_cast.stages.stage_1_categorization.spending_calculator import calculate_totals
from flow_cast.stages.stage_1_categorization.transaction_classifier import TransactionClassifier


class CategorizationService:
    def __init__(self, classifier: TransactionClassifier | None = None):
        self.classifier = classifier or TransactionClassifier()

    def run(self, transactions: pd.DataFrame, user_id: str, start=None, end=None) -> CategorizationResult:
        user_txns = filters.filter_dates(
            filters.filter_checking(filters.filter_user(transactions, user_id)), start, end
        )
        if user_txns.empty:
            raise UserNotFoundError(f"No transactions for user '{user_id}'")
        classified = self.classifier.classify(user_txns)
        return CategorizationResult(
            user_id=user_id,
            transactions=classified,
            category_spending=aggregate_by_category(classified),
            summary=calculate_totals(classified),
        )
