"""Chronological splitting. Time series are never shuffled."""
import pandas as pd


def chronological_split(
    df: pd.DataFrame, test_days: int, date_col: str = "date", user_col: str = "user_id",
    min_train_days: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per user, the last `test_days` calendar days become the test set.

    Users with fewer than `min_train_days` of training history are dropped from both sets.
    """
    last_date = df.groupby(user_col)[date_col].transform("max")
    cutoff = last_date - pd.Timedelta(days=test_days)
    train = df[df[date_col] <= cutoff]
    test = df[df[date_col] > cutoff]
    if min_train_days:
        span = train.groupby(user_col)[date_col].agg(lambda s: (s.max() - s.min()).days + 1)
        keep = span[span >= min_train_days].index
        train, test = train[train[user_col].isin(keep)], test[test[user_col].isin(keep)]
    return train.copy(), test.copy()
