"""Schema and value validation for raw datasets."""
import pandas as pd

from flow_cast.common.exceptions import DataValidationError
from flow_cast.data.schemas import REQUIRED_COLUMNS


def validate_columns(df: pd.DataFrame, name: str) -> None:
    missing = [c for c in REQUIRED_COLUMNS[name] if c not in df.columns]
    if missing:
        raise DataValidationError(f"{name}: missing required columns {missing}")


def validate_dataset(df: pd.DataFrame, name: str) -> list[str]:
    """Raise on structural problems; return human-readable warnings otherwise."""
    validate_columns(df, name)
    warnings: list[str] = []
    if df.empty:
        raise DataValidationError(f"{name}: dataset is empty")
    required_nulls = df[REQUIRED_COLUMNS[name]].isna().sum()
    for col, n in required_nulls[required_nulls > 0].items():
        warnings.append(f"{name}.{col}: {n} missing values")
    if name == "transactions":
        if df["transaction_id"].duplicated().any():
            warnings.append("transactions: duplicate transaction_id values")
        if (df["amount"] < 0).any():
            warnings.append("transactions: negative amounts (amounts are expected positive)")
    return warnings


def validate_all(datasets: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    return {name: validate_dataset(df, name) for name, df in datasets.items()}
