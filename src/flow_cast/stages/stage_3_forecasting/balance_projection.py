"""Projected balance[t] = projected balance[t-1] + forecasted net cashflow[t]."""
import pandas as pd


def project_balance(forecast: pd.DataFrame, current_balance: float) -> pd.DataFrame:
    out = forecast.copy()
    cumulative = out["forecasted_net_cashflow"].cumsum()
    out["projected_balance"] = (current_balance + cumulative).round(2)
    return out


def summarize_projection(projected: pd.DataFrame, current_balance: float) -> dict:
    min_idx = projected["projected_balance"].idxmin()
    totals = {
        key: round(float(projected[column].sum()), 2)
        for key, column in (
            ("total_inflow", "forecasted_inflow"),
            ("total_outflow", "forecasted_outflow"),
            ("expected_outflow", "expected_outflow"),
            ("net_cashflow", "forecasted_net_cashflow"),
        )
    }
    return {
        "horizon_days": len(projected),
        "current_balance": round(float(current_balance), 2),
        **totals,
        "minimum_projected_balance": round(float(projected["projected_balance"].min()), 2),
        "minimum_balance_date": projected.loc[min_idx, "date"].strftime("%Y-%m-%d"),
        "ending_projected_balance": round(float(projected["projected_balance"].iloc[-1]), 2),
    }
