"""Projected balance[t] = projected balance[t-1] + forecast net cashflow[t]."""
import pandas as pd


def project_balance(forecast: pd.DataFrame, current_balance: float) -> pd.DataFrame:
    out = forecast.copy()
    out["cumulative_net_cashflow"] = out["net_cashflow"].cumsum()
    out["projected_balance"] = current_balance + out["cumulative_net_cashflow"]
    return out


def summarize_projection(projected: pd.DataFrame, current_balance: float) -> dict:
    min_idx = projected["projected_balance"].idxmin()
    return {
        "horizon_days": int(len(projected)),
        "current_balance": round(float(current_balance), 2),
        "expected_inflow": round(float(projected["inflow"].sum()), 2),
        "expected_outflow": round(float(projected["outflow"].sum()), 2),
        "net_cashflow": round(float(projected["net_cashflow"].sum()), 2),
        "minimum_projected_balance": round(float(projected["projected_balance"].min()), 2),
        "minimum_balance_date": projected.loc[min_idx, "date"].strftime("%Y-%m-%d"),
        "ending_projected_balance": round(float(projected["projected_balance"].iloc[-1]), 2),
    }
