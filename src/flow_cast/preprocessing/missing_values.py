import pandas as pd


def fill_numeric_zero(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    out[columns] = out[columns].fillna(0.0)
    return out


def fill_categorical(df: pd.DataFrame, columns: list[str], value: str = "Unknown") -> pd.DataFrame:
    out = df.copy()
    out[columns] = out[columns].fillna(value)
    return out
