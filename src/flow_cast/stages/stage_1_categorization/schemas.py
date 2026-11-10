from dataclasses import dataclass

import pandas as pd


@dataclass
class CategorizationResult:
    user_id: str
    transactions: pd.DataFrame        # input rows + flow_class + category_group + final_category
    category_spending: pd.DataFrame   # columns: category, total, transaction_count, share, percentage
    summary: dict                     # totals: income, spending, refunds, net_cashflow, ...
    top_category: dict | None = None  # {"name", "amount", "percentage"}; None when there is no spending
    period: dict | None = None        # {"start", "end"} actually covered by the data
    model_metrics: dict | None = None # None unless an ML model was trained; never made up

    def to_response(self) -> dict:
        """API-friendly dictionary for the backend / Stage 2."""
        return {
            "stage": "categorization",
            "user_id": self.user_id,
            "period": self.period,
            "total_expenses": self.summary["total_spending"],
            "top_category": self.top_category,
            "categories": [
                {"name": row.category, "amount": row.total, "percentage": row.percentage}
                for row in self.category_spending.itertuples()
            ],
            "model_metrics": self.model_metrics,
        }
