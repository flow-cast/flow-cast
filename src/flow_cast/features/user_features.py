"""Per-user summary features from profiles and transaction history."""
import pandas as pd


def build_user_features(profiles: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """One row per user: profile fields + average daily income/spending and stability.

    `daily` must come from historical_cashflow (columns: user_id, income, expenses, net_cashflow).
    """
    stats = daily.groupby("user_id").agg(
        avg_daily_income=("income", "mean"),
        avg_daily_spending=("expenses", "mean"),
        net_cashflow_std=("net_cashflow", "std"),
    )
    stats["spending_stability"] = 1.0 / (1.0 + stats["net_cashflow_std"].fillna(0))
    return profiles.merge(stats.reset_index(), on="user_id", how="left")
