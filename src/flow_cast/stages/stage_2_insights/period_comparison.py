"""Period comparisons: month-over-month per category, and rolling 30/60/90-day windows."""
import pandas as pd

from flow_cast.common.constants import EXPENSE, INCOME, REFUND
from flow_cast.common.paths import load_config

CHANGE_COLUMNS = ["category", "previous", "current", "delta", "change_pct", "typical_swing",
                  "is_new", "is_material", "previous_month", "current_month"]


def complete_months(df: pd.DataFrame) -> list[pd.Period]:
    """Months in the data, dropping the last one if the data stops before its final day.

    E.g. data ending 2025-12-30 makes December partial, so Oct vs Nov is compared.
    """
    if df.empty:
        return []
    months = sorted(df["transaction_date"].dt.to_period("M").unique())
    last_date = df["transaction_date"].max().normalize()
    if last_date != last_date + pd.offsets.MonthEnd(0):
        months = months[:-1]
    return months


def compare_last_two_months(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Category spending in the latest complete month vs the one before it.

    A change is `is_material` only if it is large in both % and dollars AND bigger than
    the user's normal month-to-month swing for that category; random monthly draws in
    the synthetic data otherwise produce many "up 220%" lines that mean nothing.
    A category with $0 the previous month is `is_new` (no infinite percentage).
    """
    cfg = (config or load_config("insights_config"))["period_comparison"]
    months = complete_months(df)
    if len(months) < 2:
        return pd.DataFrame(columns=CHANGE_COLUMNS)

    exp = df[df["flow_class"] == EXPENSE]
    ym = exp["transaction_date"].dt.to_period("M")
    pivot = exp[ym.isin(months)].pivot_table(
        index=ym[ym.isin(months)], columns="category", values="amount", aggfunc="sum", fill_value=0,
    ).reindex(months, fill_value=0).astype(float)
    prev_m, cur_m = months[-2], months[-1]

    # Normal swing = median absolute month-to-month change BEFORE the current month.
    past_swings = pivot.loc[:prev_m].diff().abs().iloc[1:]
    typical = past_swings.median() if len(past_swings) else pd.Series(0.0, index=pivot.columns)

    out = pd.DataFrame({
        "previous": pivot.loc[prev_m],
        "current": pivot.loc[cur_m],
        "typical_swing": typical.fillna(0.0),
    }).rename_axis("category").reset_index()
    out = out[(out["previous"] > 0) | (out["current"] > 0)]
    out["delta"] = out["current"] - out["previous"]
    out["is_new"] = (out["previous"] == 0) & (out["current"] > 0)
    out["change_pct"] = (out["delta"] / out["previous"].where(out["previous"] > 0)) * 100

    big_dollars = out["delta"].abs() >= cfg["min_change_dollars"]
    big_pct = out["change_pct"].abs() >= cfg["min_change_pct"]
    beyond_normal = out["delta"].abs() > cfg["swing_multiplier"] * out["typical_swing"]
    out["is_material"] = big_dollars & beyond_normal & (big_pct | out["is_new"])
    out["previous_month"], out["current_month"] = str(prev_m), str(cur_m)

    out = out.round({"previous": 2, "current": 2, "delta": 2, "change_pct": 1, "typical_swing": 2})
    return out[CHANGE_COLUMNS].sort_values("delta", key=abs, ascending=False).reset_index(drop=True)


def _window_totals(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    w = df[(df["transaction_date"] >= start) & (df["transaction_date"] <= end)]
    spending, income, refunds = (float(w.loc[w["flow_class"] == cls, "amount"].sum())
                                 for cls in (EXPENSE, INCOME, REFUND))
    days = (end - start).days + 1
    return {
        "start_date": str(start.date()), "end_date": str(end.date()),
        "spending": round(spending, 2), "income": round(income, 2),
        "net_cashflow": round(income + refunds - spending, 2),
        "avg_daily_spending": round(spending / days, 2),
    }


def compare_windows(df: pd.DataFrame, end, config: dict | None = None) -> list[dict]:
    """For each N in (30, 60, 90): the last N days vs the N days before them.

    Windows are non-overlapping (current vs previous) and their dates are returned so
    the frontend can label them. `previous_complete` is False when history does not
    reach back far enough, so a short previous window is never compared silently.
    """
    cfg = (config or load_config("insights_config"))["period_comparison"]
    if df.empty:
        return []
    end = pd.Timestamp(end).normalize()
    history_start = df["transaction_date"].min()
    out = []
    for days in cfg["comparison_windows"]:
        cur_start = end - pd.Timedelta(days=days - 1)
        prev_end = cur_start - pd.Timedelta(days=1)
        prev_start = prev_end - pd.Timedelta(days=days - 1)
        current = _window_totals(df, cur_start, end)
        previous = _window_totals(df, prev_start, prev_end)
        delta = current["spending"] - previous["spending"]
        out.append({
            "window_days": days,
            "current": current,
            "previous": previous,
            "previous_complete": bool(prev_start >= history_start),
            "spending_delta": round(delta, 2),
            "spending_change_pct": round(delta / previous["spending"] * 100, 1)
            if previous["spending"] > 0 else None,
        })
    return out
