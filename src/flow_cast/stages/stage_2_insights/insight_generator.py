"""Turn computed results into structured Insight cards, then rank them.

Order of work: numbers (other modules) -> Insight with evidence (here) -> wording
(phrasing.py). Every headline is rendered from the same values stored in `evidence`,
so each sentence can be traced back to a calculation.
"""
import pandas as pd

from flow_cast.common.constants import EXPENSE
from flow_cast.stages.stage_2_insights.phrasing import (
    Phraser,
    money,
    money_cents,
    percent,
    signed_percent,
)
from flow_cast.stages.stage_2_insights.rephrase import rephrase
from flow_cast.stages.stage_2_insights.schemas import SEVERITY_ORDER, Insight

DAYS_PER_MONTH = 365.25 / 12


def _num(value) -> float:
    """Plain float rounded to cents (keeps numpy types and NaN out of the API)."""
    return round(float(value), 2)


def _month_label(period: str, other: str) -> str:
    """'2025-11' -> 'November'; the year is added only when the two months differ in year."""
    p, o = pd.Period(period), pd.Period(other)
    return p.strftime("%B") if p.year == o.year else p.strftime("%B %Y")


# ---------------------------------------------------------------- one builder per type

def top_category_insight(category_spending: pd.DataFrame, category_groups: dict,
                         phraser: Phraser) -> list[Insight]:
    if category_spending.empty:
        return []
    top = category_spending.iloc[0]
    flexible = category_spending[category_spending["category"].map(category_groups) != "fixed"]
    # Rent is fixed every month; presenting it as "your biggest expense" is not a discovery.
    if category_groups.get(top["category"]) == "fixed" and not flexible.empty:
        row = flexible.iloc[0]
        headline = phraser.render("top_flexible_category", fixed=top["category"], category=row["category"],
                                  amount=money(row["total"]), share=percent(row["share"]))
    else:
        row = top
        headline = phraser.render("top_category", category=row["category"],
                                  amount=money(row["total"]), share=percent(row["share"]))
    return [Insight(
        type="top_category", severity="info", headline=headline,
        evidence={"category": row["category"], "amount": _num(row["total"]),
                  "share": round(float(row["share"]), 4), "largest_overall": top["category"]},
        why_it_matters="Your largest flexible category is usually where changes save the most.",
        action=f"You could look at recent {row['category']} purchases to see what drives this total.",
        impact=_num(row["total"]),
    )]


def category_change_insights(changes: pd.DataFrame, max_items: int, phraser: Phraser) -> list[Insight]:
    if changes.empty:
        return []
    out = []
    for r in changes[changes["is_material"]].head(max_items).itertuples():
        m1 = _month_label(r.previous_month, r.current_month)
        m2 = _month_label(r.current_month, r.previous_month)
        if r.is_new:
            headline = phraser.render("category_new", category=r.category, amount=money(r.current), m1=m1, m2=m2)
        else:
            key = "category_up" if r.delta > 0 else "category_down"
            headline = phraser.render(key, category=r.category, delta=money(r.delta), m1=m1, m2=m2,
                                      pct=signed_percent(r.change_pct))
        out.append(Insight(
            type="category_change", severity="watch" if r.delta > 0 else "info", headline=headline,
            evidence={"category": r.category, "previous_month": r.previous_month,
                      "current_month": r.current_month, "previous_amount": _num(r.previous),
                      "current_amount": _num(r.current), "delta": _num(r.delta),
                      "percentage_change": None if pd.isna(r.change_pct) else _num(r.change_pct),
                      "typical_monthly_swing": _num(r.typical_swing), "is_new": bool(r.is_new)},
            why_it_matters=f"This change is larger than your usual month-to-month swing in {r.category}.",
            action=f"You could review {r.category} transactions from {m2} to see what changed."
            if r.delta > 0 else None,
            impact=abs(_num(r.delta)),
        ))
    return out


def recurring_insight(recurring: pd.DataFrame, history: pd.DataFrame, phraser: Phraser) -> list[Insight]:
    active = recurring[recurring["is_active"]] if not recurring.empty else recurring
    if active.empty:
        return []
    monthly = float(active["monthly_amount"].sum())
    # Average monthly spending over the whole history, to express the recurring share.
    spend = history.loc[history["flow_class"] == EXPENSE, "amount"].sum()
    days = (history["transaction_date"].max() - history["transaction_date"].min()).days + 1
    avg_monthly_spend = spend / (days / DAYS_PER_MONTH) if days > 0 else 0.0
    share = monthly / avg_monthly_spend if avg_monthly_spend > 0 else 0.0
    headline = phraser.render("recurring", count=len(active), monthly=money(monthly), share=percent(share))
    return [Insight(
        type="recurring_payment", severity="info", headline=headline,
        evidence={"count": len(active), "monthly_total": _num(monthly),
                  "share_of_spending": round(share, 4), "avg_monthly_spending": _num(avg_monthly_spend),
                  "payments": [{"merchant": r.merchant, "cadence": r.cadence, "avg_amount": _num(r.avg_amount),
                                "monthly_amount": _num(r.monthly_amount)} for r in active.itertuples()]},
        why_it_matters="Regular payments are committed money: they leave your account every cycle.",
        action="You could check whether every subscription is still worth keeping.",
        impact=_num(monthly),
    )]


def anomaly_insights(anomalies: pd.DataFrame, max_items: int, phraser: Phraser) -> list[Insight]:
    out = []
    for r in anomalies.head(max_items).itertuples():
        d = pd.Timestamp(r.transaction_date)
        headline = phraser.render(
            "anomaly", date=f"{d.day} {d:%b %Y}", amount=money_cents(r.amount), merchant=r.merchant,
            ratio=f"{r.ratio_to_usual:.0f}" if r.ratio_to_usual >= 2 else f"{r.ratio_to_usual:.1f}",
            usual=money(r.median), category=r.category,
        )
        out.append(Insight(
            type="anomaly", severity="watch", headline=headline,
            evidence={"date": str(d.date()), "merchant": r.merchant, "category": r.category,
                      "amount": _num(r.amount), "usual_amount": _num(r.median),
                      "ratio_to_usual": float(r.ratio_to_usual), "unusualness_score": _num(r.robust_z)},
            why_it_matters="This payment is far above what you normally spend in this category.",
            action="If you don't recognise it, you could check it with your bank.",
            impact=_num(r.amount - r.median),
        ))
    return out


def income_vs_spending_insight(ivs: dict, period: dict | None, phraser: Phraser) -> list[Insight]:
    income, spending = ivs["income"], ivs["spending"]
    if income <= 0 and spending <= 0:
        return []
    if income <= 0:
        headline, severity = phraser.render("no_income", spending=money(spending)), "watch"
    elif spending > income:
        headline = phraser.render("overspend", income=money(income), spending=money(spending),
                                  pct=percent(spending / income - 1))
        severity = "alert"
    else:
        headline = phraser.render("saved", income=money(income), spending=money(spending),
                                  pct=percent(ivs["savings_rate"]))
        severity = "watch" if ivs["savings_rate"] < 0.10 else "info"
    return [Insight(
        type="income_vs_spending", severity=severity, headline=headline,
        evidence={**ivs, "period": period},
        why_it_matters="Spending more than you earn has to be covered by savings or debt.",
        action="You could set a monthly spending limit a little below your income." if severity != "info" else None,
        impact=abs(_num(ivs["net_cashflow"])),
    )]


def window_insight(windows: list[dict], cfg: dict, phraser: Phraser) -> list[Insight]:
    """Last 30 days vs the 30 days before, reported only when material."""
    w = next((w for w in windows if w["window_days"] == 30 and w["previous_complete"]), None)
    if w is None or w["spending_change_pct"] is None:
        return []
    delta, pct = w["spending_delta"], w["spending_change_pct"]
    if abs(delta) < cfg["min_change_dollars"] or abs(pct) < cfg["min_change_pct"]:
        return []
    key = "window_up" if delta > 0 else "window_down"
    headline = phraser.render(key, delta=money(delta), n=30, pct=signed_percent(pct))
    return [Insight(
        type="spending_trend", severity="watch" if delta > 0 else "info", headline=headline,
        evidence=w,
        why_it_matters="A sustained change in total spending affects your balance more than any single purchase.",
        action="You could compare the two periods by category to see where the change came from."
        if delta > 0 else None,
        impact=abs(_num(delta)),
    )]


def reserve_insight(reserve: dict | None, phraser: Phraser) -> list[Insight]:
    if not reserve:
        return []
    facts = {"reserve": money(reserve["minimum_reserve"]), "days": reserve["days"]}
    if reserve["days_at_or_below"] == 0:
        headline, severity = phraser.render("reserve_ok", **facts), "info"
    else:
        headline = phraser.render("reserve_below", days_below=reserve["days_at_or_below"],
                                  pct=percent(reserve["pct_at_or_below"]), **facts)
        below_now = reserve["current_balance"] <= reserve["minimum_reserve"]
        severity = "alert" if below_now or reserve["pct_at_or_below"] >= 0.25 else "watch"
    return [Insight(
        type="reserve_pressure", severity=severity, headline=headline, evidence=reserve,
        why_it_matters="Dropping below your cushion leaves no buffer for an unexpected bill.",
        action="You could move a bill date or set aside money right after payday." if severity != "info" else None,
        impact=reserve["max_shortfall"],
    )]


# ---------------------------------------------------------------- ranking and wording

def rank_insights(cards: list[Insight]) -> list[Insight]:
    """Severity first (alert > watch > info), then dollar impact, largest first."""
    return sorted(cards, key=lambda c: (SEVERITY_ORDER[c.severity], -c.impact))


def rephrase_top(cards: list[Insight], top_n: int, model: str) -> None:
    """Optionally reword the headlines that will be shown; numbers are verified in rephrase()."""
    for card in cards[:top_n]:
        card.headline = rephrase(card.headline, model, protected=[card.evidence.get("merchant")])
