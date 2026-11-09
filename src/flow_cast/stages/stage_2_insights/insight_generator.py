"""Turn calculated results into user-readable sentences. Every sentence cites a computed number."""
import pandas as pd

from flow_cast.common.paths import load_config


def generate_insights(
    category_spending: pd.DataFrame, monthly: pd.DataFrame, changes: pd.DataFrame,
    recurring: pd.DataFrame, anomalies: pd.DataFrame, income_vs_spending: dict,
) -> list[str]:
    cfg = load_config("insights_config")
    out: list[str] = []
    if len(category_spending):
        top = category_spending.iloc[0]
        out.append(f"Your top spending category is {top['category']} "
                   f"(${top['total']:,.0f}, {top['share']:.0%} of spending).")
    rate = income_vs_spending["savings_rate"]
    out.append(f"You saved {rate:.0%} of income over the period." if rate >= 0
               else f"You spent {abs(rate):.0%} more than you earned over the period.")
    threshold = cfg["period_comparison"]["min_change_pct_to_report"]
    for _, r in changes.dropna(subset=["change_pct"]).head(10).iterrows():
        if abs(r["change_pct"]) >= threshold:
            verb = "increased" if r["change_pct"] > 0 else "decreased"
            out.append(f"{r['category']} spending {verb} by {abs(r['change_pct']):.0f}% "
                       f"compared with the previous month.")
    if len(recurring):
        out.append(f"Found {len(recurring)} recurring payments totalling about "
                   f"${recurring['avg_amount'].sum():,.0f} per cycle.")
    if len(anomalies):
        out.append(f"Detected {len(anomalies)} unusually large transactions; the largest was "
                   f"${anomalies['amount'].max():,.0f}.")
    return out
