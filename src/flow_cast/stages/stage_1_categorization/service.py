"""Stage 1 orchestration: filter -> classify -> final category -> aggregate -> totals."""
import pandas as pd

from flow_cast.common.exceptions import UserNotFoundError
from flow_cast.stages.stage_1_categorization import filters
from flow_cast.stages.stage_1_categorization.category_aggregator import (
    aggregate_by_category,
    find_top_category,
)
from flow_cast.stages.stage_1_categorization.category_resolver import add_final_category
from flow_cast.stages.stage_1_categorization.schemas import CategorizationResult
from flow_cast.stages.stage_1_categorization.spending_calculator import calculate_totals
from flow_cast.stages.stage_1_categorization.transaction_classifier import TransactionClassifier


class CategorizationService:
    def __init__(self, classifier: TransactionClassifier | None = None, model=None, model_metrics: dict | None = None):
        """`model` is an optional trained text classifier for uncategorized rows;
        without it, keyword rules are used. `model_metrics` is passed through as-is."""
        self.classifier = classifier or TransactionClassifier()
        self.model = model
        self.model_metrics = model_metrics

    def run(self, transactions: pd.DataFrame, user_id: str, start=None, end=None, days: int | None = None) -> CategorizationResult:
        """Categorize one user's spending.

        Period: pass `start`/`end`, or `days` for "the last N days" counted back
        from the user's latest transaction.
        """
        user_txns = filters.filter_checking(filters.filter_user(transactions, user_id))
        if days is not None and not user_txns.empty:
            end = end or user_txns["transaction_date"].max()
            start = pd.Timestamp(end) - pd.Timedelta(days=days - 1)
        period_txns = filters.filter_dates(user_txns, start, end)
        if period_txns.empty:
            raise UserNotFoundError(f"No transactions for user '{user_id}'")

        classified = self.classifier.classify(period_txns)
        classified = add_final_category(classified, model=self.model)
        category_spending = aggregate_by_category(classified)
        return CategorizationResult(
            user_id=user_id,
            transactions=classified,
            category_spending=category_spending,
            summary=calculate_totals(classified),
            top_category=find_top_category(category_spending),
            period={
                "start": str(classified["transaction_date"].min().date()),
                "end": str(classified["transaction_date"].max().date()),
            },
            model_metrics=self.model_metrics,
        )
