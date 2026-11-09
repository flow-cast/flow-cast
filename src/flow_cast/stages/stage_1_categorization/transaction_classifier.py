"""Rule-based classification of transactions into INCOME / EXPENSE / TRANSFER / REFUND / OTHER."""
import pandas as pd

from flow_cast.common.constants import OTHER
from flow_cast.common.paths import load_config


class TransactionClassifier:
    def __init__(self, config: dict | None = None):
        self.config = config or load_config("categorization_config")
        self._type_to_class = {
            t: cls for cls, types in self.config["transaction_classes"].items() for t in types
        }
        self._category_groups = self.config["category_groups"]
        self._default_group = self.config["default_group"]

    def classify(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["flow_class"] = out["transaction_type"].map(self._type_to_class).fillna(OTHER)
        out["category_group"] = out["category"].map(self._category_groups).fillna(self._default_group)
        return out
