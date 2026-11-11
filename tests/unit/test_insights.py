"""Stage 2 tests. Small hand-made data so every expected number is obvious."""
import json
import math
from dataclasses import asdict

import pandas as pd
import pytest

from flow_cast.data.cleaner import clean_transactions
from flow_cast.stages.stage_1_categorization.service import CategorizationService
from flow_cast.stages.stage_1_categorization.transaction_classifier import TransactionClassifier
from flow_cast.stages.stage_2_insights.anomaly_detection import detect_anomalies
from flow_cast.stages.stage_2_insights.insight_generator import rank_insights
from flow_cast.stages.stage_2_insights.period_comparison import (
    compare_last_two_months,
    compare_windows,
)
from flow_cast.stages.stage_2_insights.phrasing import VARIANTS, Phraser
from flow_cast.stages.stage_2_insights.recurring_payments import detect_recurring
from flow_cast.stages.stage_2_insights.rephrase import facts_preserved, rephrase
from flow_cast.stages.stage_2_insights.reserve_pressure import analyze_reserve_pressure
from flow_cast.stages.stage_2_insights.schemas import Insight
from flow_cast.stages.stage_2_insights.service import InsightsService

# ------------------------------------------------------------------ helpers

def row(date, merchant, category, kind="expense", amount=10.0, user="U001", balance=1000.0, account="CHK"):
    return {
        "transaction_id": f"{user}-{date}-{merchant}-{amount}", "user_id": user,
        "account_id": f"{user}-{account}", "transaction_date": pd.Timestamp(date),
        "transaction_timestamp": f"{date} 12:00:00", "merchant": merchant, "description": merchant,
        "category": category, "transaction_type": kind, "amount": amount, "status": "completed",
        "balance_after_transaction": balance,
    }


def classified(rows) -> pd.DataFrame:
    return TransactionClassifier().classify(pd.DataFrame(rows))


def monthly_bill(merchant, category, amounts, user="U001", day=1, start="2024-01"):
    """One payment per month on a fixed day; amounts may vary."""
    months = pd.period_range(start, periods=len(amounts), freq="M")
    return [row(f"{m}-{day:02d}", merchant, category, amount=a, user=user) for m, a in zip(months, amounts)]


def run_service(rows, user="U001", days=None, **kwargs):
    df = pd.DataFrame(rows)
    categorized = CategorizationService().run(df, user, days=days)
    return InsightsService().run(categorized, history=df, seed="test", **kwargs)


# ------------------------------------------------------------------ recurring

def test_recurring_detects_variable_bills():
    # Electric swings 60 -> 150 (the old 20% amount rule missed bills like this).
    rows = monthly_bill("Electric Utility", "Utilities", [60, 150, 90, 120, 70, 140])
    result = detect_recurring(classified(rows))
    assert list(result["merchant"]) == ["Electric Utility"]
    assert result.loc[0, "cadence"] == "monthly"


def test_irregular_merchant_is_not_recurring():
    dates = ["2024-01-03", "2024-01-09", "2024-02-20", "2024-02-22", "2024-04-15", "2024-04-16"]
    rows = [row(d, "Burger Place", "Dining", amount=20) for d in dates]
    assert detect_recurring(classified(rows)).empty


def test_recurring_needs_full_history_not_the_display_period():
    rows = monthly_bill("Rent Payment", "Housing", [1000] * 6) + [row("2024-06-20", "Cafe", "Dining")]
    result = run_service(rows, days=30)  # 30-day display period sees only one rent payment
    assert result.display_period["start"] == "2024-06-01"  # Stage 1 reports the first date with data
    assert result.analysis_period["start"] == "2024-01-01"
    assert "Rent Payment" in set(result.recurring_payments["merchant"])


# ------------------------------------------------------------------ anomalies

def test_anomaly_flags_large_amount_and_ignores_recurring_bills():
    normal = [row(f"2024-01-{d:02d}", "FreshMart", "Groceries", amount=50 + d % 5) for d in range(1, 21)]
    spike = [row("2024-01-25", "FreshMart", "Groceries", amount=600)]
    bills = monthly_bill("Internet", "Utilities", [60] * 6) + monthly_bill("Electric", "Utilities", [150] * 6, day=8)
    df = classified(normal + spike + bills)
    anomalies = detect_anomalies(df, detect_recurring(df))
    assert list(anomalies["amount"]) == [600]
    assert anomalies.loc[0, "ratio_to_usual"] > 10


def test_no_expenses_gives_empty_results():
    df = classified([row("2024-01-15", "Employer", "Income", kind="income", amount=3000)])
    assert detect_anomalies(df, detect_recurring(df)).empty
    assert detect_recurring(df).empty
    assert compare_last_two_months(df).empty


# ------------------------------------------------------------------ period comparison

def _two_months(prev_amount, cur_amount, category="Shopping"):
    rows = [row("2024-01-31", "Filler", "Groceries", amount=1)]  # ensures Jan is not empty
    if prev_amount:
        rows.append(row("2024-01-10", "Store", category, amount=prev_amount))
    rows.append(row("2024-02-10", "Store", category, amount=cur_amount))
    rows.append(row("2024-02-29", "Filler", "Groceries", amount=1))  # data ends on month end
    return classified(rows)


def test_zero_previous_month_is_new_not_infinite():
    changes = compare_last_two_months(_two_months(0, 500)).set_index("category")
    assert changes.loc["Shopping", "is_new"]
    assert pd.isna(changes.loc["Shopping", "change_pct"])
    assert changes.loc["Shopping", "is_material"]


def test_small_dollar_change_is_not_material_even_if_percent_is_huge():
    changes = compare_last_two_months(_two_months(10, 40)).set_index("category")  # +300% but only $30
    assert not changes.loc["Shopping", "is_material"]


def test_partial_last_month_is_ignored():
    rows = [row("2024-01-10", "Store", "Shopping", amount=100),
            row("2024-02-10", "Store", "Shopping", amount=400),
            row("2024-03-05", "Store", "Shopping", amount=5)]  # data stops 5 March -> March partial
    changes = compare_last_two_months(classified(rows))
    assert (changes["previous_month"].iloc[0], changes["current_month"].iloc[0]) == ("2024-01", "2024-02")


def test_30_60_90_windows_have_correct_boundaries_and_exclude_transfers():
    rows = [row("2024-03-31", "Store", "Shopping", amount=100),            # current 30d
            row("2024-03-02", "Store", "Shopping", amount=100),            # first day of current 30d
            row("2024-03-01", "Store", "Shopping", amount=40),             # previous 30d
            row("2024-03-15", "Savings", "Transfer", kind="transfer_out", amount=999),
            row("2024-03-20", "Shop", "Refund", kind="refund", amount=30),
            row("2023-10-01", "Store", "Shopping", amount=1)]               # far back, full history
    windows = {w["window_days"]: w for w in compare_windows(classified(rows), "2024-03-31")}
    w30 = windows[30]
    assert (w30["current"]["start_date"], w30["previous"]["end_date"]) == ("2024-03-02", "2024-03-01")
    assert w30["current"]["spending"] == 200 and w30["previous"]["spending"] == 40
    assert w30["current"]["income"] == 0                       # refund is not income
    assert w30["current"]["net_cashflow"] == 30 - 200          # refund is an inflow
    assert set(windows) == {30, 60, 90} and windows[90]["previous_complete"]


# ------------------------------------------------------------------ reserve pressure

def test_reserve_counts_equal_and_below_and_longest_streak():
    balances = {"2024-01-01": 2000, "2024-01-02": 1000, "2024-01-03": 500, "2024-01-05": 3000}
    df = classified([row(d, "x", "Shopping", balance=b) for d, b in balances.items()])
    r = analyze_reserve_pressure(df, 1000)
    # 4 Jan has no transactions, so it carries 3 Jan's balance of 500.
    assert r["days"] == 5 and r["days_at_or_below"] == 3 and r["days_below"] == 2
    assert r["longest_streak_days"] == 3 and r["max_shortfall"] == 500
    assert r["current_balance"] == 3000


def test_reserve_uses_checking_rows_only_in_timestamp_order():
    rows = [row("2024-01-05", "Store", "Shopping", balance=2400),
            row("2024-01-05", "Savings", "Transfer", kind="transfer_in", balance=240, account="SAV")]
    result = run_service(rows, minimum_reserve=1000)
    assert result.reserve_pressure["current_balance"] == 2400  # not the savings leg


def test_no_reserve_gives_no_reserve_insight():
    assert analyze_reserve_pressure(classified([row("2024-01-01", "x", "Shopping")]), None) is None


# ------------------------------------------------------------------ service, isolation, output

def _rich_user(user="U001", amount=50):
    rows = monthly_bill("Rent Payment", "Housing", [1000] * 4, user=user)
    rows += [row(f"2024-0{m}-15", "Employer", "Income", kind="income", amount=900, user=user) for m in range(1, 5)]
    rows += [row(f"2024-0{m}-{d:02d}", "FreshMart", "Groceries", amount=amount, user=user)
             for m in range(1, 5) for d in (3, 10, 17, 24)]
    return rows


def test_user_isolation():
    alone = run_service(_rich_user("U001"))
    mixed = run_service(_rich_user("U001") + _rich_user("U002", amount=5000))
    assert [c.headline for c in alone.cards] == [c.headline for c in mixed.cards]
    assert alone.income_vs_spending == mixed.income_vs_spending


def test_output_is_json_safe_and_has_disclaimer():
    result = run_service(_rich_user(), minimum_reserve=1000)
    json.dumps([asdict(c) for c in result.cards], allow_nan=False)
    json.dumps(result.period_comparisons, allow_nan=False)
    assert result.disclaimer
    assert {"income_vs_spending", "reserve_pressure", "recurring_payment"} <= {c.type for c in result.cards}


def test_duplicate_transactions_are_dropped_before_analysis():
    rows = _rich_user()
    df = clean_transactions(pd.DataFrame(rows + rows[:3]))
    assert len(df) == len(rows)


def test_income_only_user_does_not_crash():
    result = run_service([row("2024-01-15", "Employer", "Income", kind="income", amount=3000)])
    assert all(not math.isnan(v) for v in result.income_vs_spending.values())


# ------------------------------------------------------------------ wording and ranking

def test_wording_is_deterministic_for_a_seed():
    a = run_service(_rich_user(), minimum_reserve=1000)
    b = run_service(_rich_user(), minimum_reserve=1000)
    assert [c.headline for c in a.cards] == [c.headline for c in b.cards]


def test_phrasing_never_repeats_on_one_screen():
    phraser = Phraser("U001", seed=1)
    facts = {"category": "Dining", "delta": "$100", "m1": "May", "m2": "June", "pct": "+50%"}
    lines = [phraser.render("category_up", **facts) for _ in VARIANTS["category_up"]]
    assert len(set(lines)) == len(lines)


def test_ranking_is_severity_then_impact():
    def card(sev, impact):
        return Insight("t", sev, f"{sev}{impact}", {}, "", None, impact)
    ranked = rank_insights([card("info", 900), card("alert", 10), card("watch", 50), card("watch", 500)])
    assert [c.headline for c in ranked] == ["alert10", "watch500", "watch50", "info900"]


# ------------------------------------------------------------------ optional LLM rephrase

SENTENCE = "On 16 Feb 2024 you paid $491.96 at Salon, about 9x your usual $55."


def test_rephrase_falls_back_when_a_number_changes():
    assert rephrase(SENTENCE, "m", call=lambda s, m: s.replace("491.96", "492")) == SENTENCE


def test_rephrase_falls_back_on_error():
    def boom(s, m):
        raise RuntimeError("no API key")
    assert rephrase(SENTENCE, "m", call=boom) == SENTENCE


def test_rephrase_masks_merchant_and_accepts_valid_rewrite():
    sent = []

    def fake(s, m):
        sent.append(s)
        return "You paid $491.96 at [[1]] on 16 Feb 2024, about 9x your usual $55."
    out = rephrase(SENTENCE, "m", protected=["Salon"], call=fake)
    assert "Salon" not in sent[0]
    assert out == "You paid $491.96 at Salon on 16 Feb 2024, about 9x your usual $55."
    assert facts_preserved(SENTENCE, out)


# ------------------------------------------------------------------ API (uses the repository data)

def test_insights_api_with_period():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from flow_cast.api.main import app

    client = TestClient(app)
    body = client.get("/api/v1/insights/U001", params={"days": 30}).json()
    assert body["display_period"]["start"] == "2025-12-01"
    assert body["analysis_period"]["start"] == "2024-01-01"
    assert 0 < len(body["cards"]) <= 5 and body["disclaimer"]
    assert client.get("/api/v1/insights/NOPE").status_code == 404
    assert client.get("/api/v1/overview/U001").status_code == 200
