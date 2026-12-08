"""Turn pipeline results into the values the dashboard draws.

Presentation only: nothing here forecasts or scores. Every number comes from the
WorkflowContext produced by Stages 1-4.
"""
import pandas as pd

from flow_cast.pipeline.workflow_context import WorkflowContext
from flow_cast.stages.stage_1_categorization.filters import filter_checking

HISTORY_DAYS = 60

INSIGHT_LABELS = {
    "reserve_pressure": "Reserve pressure",
    "income_vs_spending": "Income vs spending",
    "anomaly": "Unusual payment",
    "top_category": "Top category",
    "category_change": "Category change",
    "recurring_payment": "Recurring bill",
    "spending_trend": "Trend",
}


def money(value, decimals: int = 0) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    sign = "-" if round(value, decimals) < 0 else ""
    return f"{sign}${abs(value):,.{decimals}f}"


def day(value) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    ts = pd.Timestamp(value)
    return f"{ts.day} {ts:%b %Y}"


def model_label(model_used: str) -> str:
    return "Random Forest" if model_used == "RandomForestRegressor" else model_used


def balance_history(ctx: WorkflowContext, days: int = HISTORY_DAYS) -> pd.DataFrame:
    """Closing checking balance for each of the last `days` calendar days."""
    tx = filter_checking(ctx.transactions)
    tx = tx[tx["user_id"] == ctx.user_id]
    order = [c for c in ("transaction_date", "transaction_timestamp") if c in tx]
    closing = (tx.sort_values(order, kind="stable")
               .groupby("transaction_date")["balance_after_transaction"].last())
    closing = closing.reindex(pd.date_range(closing.index.min(), closing.index.max())).ffill()
    return closing.tail(days).rename_axis("date").rename("balance").reset_index()


def balance_path(ctx: WorkflowContext) -> pd.DataFrame:
    """History followed by the projection; the last actual day starts the forecast line."""
    history = balance_history(ctx).assign(series="Actual")
    forecast = (ctx.forecast.daily[["date", "projected_balance"]]
                .rename(columns={"projected_balance": "balance"}).assign(series="Forecast"))
    joint = history.tail(1).assign(series="Forecast")
    return pd.concat([history, joint, forecast], ignore_index=True)


def headline(ctx: WorkflowContext, who: str) -> str:
    risk, days = ctx.risk, ctx.forecast.summary["horizon_days"]
    if risk.breach_days:
        return (f"{who} falls below the {money(risk.required_reserve)} reserve on "
                f"{risk.breach_days} of the next {days} days")
    return f"{who} holds the {money(risk.required_reserve)} reserve for all {days} forecast days"


def risk_headline(ctx: WorkflowContext) -> str:
    risk, days = ctx.risk, ctx.forecast.summary["horizon_days"]
    if not risk.breach_days:
        return f"Reserve stays covered; lowest point {money(risk.minimum_projected_balance)}"
    ending = (f", recovering {day(risk.recovery_date)}" if risk.recovery_date
              else f", with no recovery in {days} days")
    return f"Short by up to {money(risk.max_shortfall)}{ending}"
