from dataclasses import dataclass

import pandas as pd


@dataclass
class CategorizationResult:
    user_id: str
    transactions: pd.DataFrame        # input rows + flow_class + category_group
    category_spending: pd.DataFrame   # columns: category, total, share, transaction_count
    summary: dict                     # totals: income, spending, refunds, net_cashflow, ...
