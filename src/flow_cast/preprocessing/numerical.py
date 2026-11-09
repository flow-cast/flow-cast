import pandas as pd


def clip_outliers(series: pd.Series, lower_q: float = 0.001, upper_q: float = 0.999) -> pd.Series:
    """Winsorise. Quantiles must be computed on training data only when used for modelling."""
    return series.clip(series.quantile(lower_q), series.quantile(upper_q))


def safe_divide(num: pd.Series, den: pd.Series) -> pd.Series:
    """Element-wise division returning 0 where the denominator is 0."""
    return (num / den.where(den != 0)).fillna(0.0)
