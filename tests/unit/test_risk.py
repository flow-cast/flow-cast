"""Stage 4: scoring components, classification, override, validation, explanations, integration.

Expected values are worked out by hand in the comments, not recomputed with the implementation.
"""
import copy
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from flow_cast.api import dependencies
from flow_cast.api.main import app
from flow_cast.common.exceptions import ConfigError, DataValidationError
from flow_cast.pipeline.inference_pipeline import InferencePipeline
from flow_cast.pipeline.stage_pipeline import StagePipeline
from flow_cast.stages.stage_3_forecasting.schemas import ForecastResult
from flow_cast.stages.stage_3_forecasting.service import ForecastService
from flow_cast.stages.stage_4_risk.breach_detection import detect_breaches
from flow_cast.stages.stage_4_risk.config import load_risk_config
from flow_cast.stages.stage_4_risk.evaluation import (
    monotonicity_checks,
    score_path,
    simulated_path,
    weight_sensitivity,
)
from flow_cast.stages.stage_4_risk.input_validation import prepare_forecast
from flow_cast.stages.stage_4_risk.reserve_checker import resolve_reserve
from flow_cast.stages.stage_4_risk.risk_scoring import compute_components, weighted_score
from flow_cast.stages.stage_4_risk.service import RiskService
from flow_cast.stages.stage_4_risk.thresholds import classify, status_for_score

CFG = load_risk_config()
RESERVE = 1000.0
# The specification's example: dips to 700 on day 3, recovers on day 5.
DIP = [1500, 1200, 700, 850, 1100, 1300, 1500, 1500, 1500, 1500]


def forecast(balances, user="U_TEST", start="2026-01-01", current=None, **extra) -> ForecastResult:
    daily = simulated_path(balances, start)
    for column, values in extra.items():
        daily[column] = values
    first = float(balances[0]) if current is None else current
    return ForecastResult(user, first, daily, {"horizon_days": len(daily)}, "test")


def cfg_with(**changes) -> dict:
    cfg = copy.deepcopy(CFG)
    cfg.update(changes)
    return cfg


# --- scoring components (hand-computed) ---

def test_components_for_the_specification_example():
    path = simulated_path(DIP)
    breach = detect_breaches(path, RESERVE)
    c = compute_components(path, RESERVE, breach, CFG)
    assert breach["breach_days"] == 2 and breach["first_breach_date"] == "2026-01-03"
    assert c["shortfall"] == pytest.approx(0.3)            # (1000 - 700) / 1000
    assert c["duration"] == pytest.approx(0.2)             # 2 / 10
    assert c["proximity"] == pytest.approx(1.0)            # breached -> headroom 0
    # mean 1265; sum of squared deviations 800,250; population std = sqrt(80,025) = 282.886
    assert c["volatility"] == pytest.approx(0.282886, abs=1e-6)
    # 100 * (0.4*0.3 + 0.25*0.2 + 0.2*1 + 0.15*0.282886) = 41.2433
    assert weighted_score(c, CFG) == pytest.approx(41.2433, abs=1e-4)


def test_spec_example_is_not_judged_by_its_ending_balance():
    res = RiskService().run(forecast(DIP), RESERVE)
    assert res.score == 41.2 and res.status == "MEDIUM"
    assert res.reserve_breached and res.recovery_expected and res.recovery_date == "2026-01-05"
    assert res.max_shortfall == 300.0 and res.minimum_projected_balance == 700.0


def test_constant_healthy_balance_scores_zero():
    # headroom 2000 >= 1 x reserve -> proximity 0; constant path -> sigma 0
    r = score_path(simulated_path([3000] * 30), RESERVE)
    assert r["score"] == 0.0 and r["status"] == "LOW" and r["breach_days"] == 0


def test_proximity_is_linear_in_headroom():
    # lowest point 500 above a 1000 reserve -> closeness 1 - 500/1000 = 0.5 -> 0.2*0.5*100 = 10
    r = score_path(simulated_path([1500] * 30), RESERVE)
    assert r["proximity"] == pytest.approx(0.5) and r["score"] == 10.0


def test_every_term_is_clipped_to_one():
    r = score_path(simulated_path([-50_000] * 5 + [90_000] * 5), RESERVE)
    for k in ("shortfall", "duration", "proximity", "volatility"):
        assert 0.0 <= r[k] <= 1.0
    assert r["score"] <= 100.0


def test_volatility_basis_net_cashflow_uses_daily_net():
    # net cashflow 0, +100, -100, +100, ... -> population std is computed on these
    path = simulated_path([1000 + 100 * (i % 2) + 5000 for i in range(10)])
    c = compute_components(path, RESERVE, detect_breaches(path, RESERVE),
                           cfg_with(volatility_basis="net_cashflow"))
    expected = np.std(path["forecasted_net_cashflow"].to_numpy()) / RESERVE
    assert c["volatility"] == pytest.approx(expected)
    assert c["volatility"] != pytest.approx(
        compute_components(path, RESERVE, detect_breaches(path, RESERVE), CFG)["volatility"])


# --- classification and override ---

@pytest.mark.parametrize("score,status", [
    (0.0, "LOW"), (24.9, "LOW"), (25.0, "MEDIUM"), (25.1, "MEDIUM"),
    (49.9, "MEDIUM"), (50.0, "HIGH"), (50.1, "HIGH"),
    (74.9, "HIGH"), (75.0, "CRITICAL"), (75.1, "CRITICAL"), (100.0, "CRITICAL"),
])
def test_threshold_boundaries_are_inclusive_lower_bounds(score, status):
    assert status_for_score(score, CFG) == status


def test_negative_balance_forces_critical_even_after_recovery():
    # one negative day, then recovered; weighted score stays below the CRITICAL threshold
    path = [5000] * 10 + [-1] + [5000] * 19
    res = RiskService().run(forecast(path), RESERVE)
    assert res.score < 75 and res.score_status != "CRITICAL"
    assert res.status == "CRITICAL" and res.negative_balance_override_applied
    assert res.recovery_expected and res.first_negative_date == "2026-01-11"
    assert "negative-balance rule" in res.explanation


def test_override_can_be_disabled_in_config():
    assert classify(10.0, True, cfg_with(critical_if_balance_negative=False))[0] == "LOW"


def test_score_equals_sum_of_contributions():
    res = RiskService().run(forecast(DIP), RESERVE)
    assert sum(c.contribution for c in res.components.values()) == pytest.approx(res.score, abs=0.05)
    assert {k: c.weight for k, c in res.components.items()} == CFG["scoring_weights"]


# --- breaches and recovery ---

def test_multiple_breaches_are_separate_periods_and_days_are_totalled():
    path = [1500, 900, 800, 1500, 1500, 950, 1500, 1500]
    b = detect_breaches(simulated_path(path), RESERVE)
    assert [(p.start_date, p.days, p.recovery_date) for p in b["periods"]] == [
        ("2026-01-02", 2, "2026-01-04"), ("2026-01-06", 1, "2026-01-07")]
    assert b["breach_days"] == 3 and b["max_shortfall"] == pytest.approx(200)


def test_breach_to_the_end_does_not_recover():
    b = detect_breaches(simulated_path([1500, 1200, 900, 800]), RESERVE)
    assert not b["recovers_by_end"] and b["periods"][0].recovery_date is None


def test_recovery_on_the_final_day():
    b = detect_breaches(simulated_path([900, 900, 900, 1000]), RESERVE)
    assert b["recovers_by_end"] and b["recovery_date"] == "2026-01-04"


def test_balance_exactly_at_reserve_is_not_a_breach():
    b = detect_breaches(simulated_path([1000.0] * 5), RESERVE)
    assert b["breach_days"] == 0
    assert score_path(simulated_path([1000.0] * 5), RESERVE)["proximity"] == 1.0


def test_one_day_forecast():
    res = RiskService().run(forecast([800]), RESERVE)
    # depth 0.2, duration 1, proximity 1, sigma 0 -> 100*(0.08+0.25+0.2) = 53
    assert res.score == 53.0 and res.status == "HIGH" and not res.recovery_expected


def test_large_values_and_tiny_reserve():
    res = RiskService().run(forecast([1e12, 2e12, 3e12]), 0.01)
    # no breach, huge headroom -> only volatility (clipped to 1) counts: 0.15 * 100 = 15
    assert res.score == 15.0 and res.status == "LOW" and not res.reserve_breached


# --- configuration validation ---

@pytest.mark.parametrize("bad", [
    {"scoring_weights": {"shortfall": 0.5, "duration": 0.25, "proximity": 0.2, "volatility": 0.15}},
    {"scoring_weights": {"shortfall": -0.1, "duration": 0.5, "proximity": 0.45, "volatility": 0.15}},
    {"scoring_weights": {"shortfall": 0.4, "duration": 0.25, "proximity": 0.35}},
    {"scoring_weights": {"shortfall": True, "duration": 0.0, "proximity": 0.0, "volatility": 0.0}},
    {"status_thresholds": {"LOW": 0, "MEDIUM": 50, "HIGH": 25, "CRITICAL": 75}},
    {"status_thresholds": {"LOW": 5, "MEDIUM": 25, "HIGH": 50, "CRITICAL": 75}},
    {"status_thresholds": {"LOW": 0, "MEDIUM": 25, "HIGH": 50, "CRITICAL": 120}},
    {"status_thresholds": {"LOW": 0, "MEDIUM": 25, "HIGH": 50}},
    {"critical_if_balance_negative": "yes"},
    {"proximity_headroom_multiple": 0},
    {"volatility_basis": "income"},
    {"score_decimals": -1},
    {"default_minimum_reserve": -5},
])
def test_invalid_config_is_rejected(bad):
    with pytest.raises(ConfigError):
        load_risk_config(cfg_with(**bad))


def test_missing_config_key_is_rejected():
    cfg = copy.deepcopy(CFG)
    del cfg["scoring_weights"]
    with pytest.raises(ConfigError):
        load_risk_config(cfg)


def test_shipped_config_is_valid_and_unchanged():
    assert CFG["scoring_weights"] == {"shortfall": 0.40, "duration": 0.25, "proximity": 0.20,
                                      "volatility": 0.15}
    assert CFG["status_thresholds"] == {"CRITICAL": 75, "HIGH": 50, "MEDIUM": 25, "LOW": 0}


# --- input validation ---

def _daily(**overrides):
    df = simulated_path([1500, 1400, 1300])
    for k, v in overrides.items():
        df[k] = v
    return df


@pytest.mark.parametrize("daily", [
    None,
    pd.DataFrame(),
    _daily().drop(columns="projected_balance"),
    _daily(projected_balance=[1500, np.nan, 1300]),
    _daily(projected_balance=[1500, np.inf, 1300]),
    _daily(projected_balance=[1500, "abc", 1300]),
    _daily(date=pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02"])),
    _daily(date=pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-04"])),
    _daily(date=["2026-01-01", "not a date", "2026-01-03"]),
])
def test_invalid_forecasts_are_errors(daily):
    with pytest.raises(DataValidationError):
        prepare_forecast(daily)


def test_unsorted_dates_are_sorted_with_a_warning():
    shuffled = _daily().iloc[[2, 0, 1]]
    out, warnings = prepare_forecast(shuffled)
    assert list(out["projected_balance"]) == [1500, 1400, 1300] and warnings


def test_horizon_must_match_summary():
    with pytest.raises(DataValidationError):
        prepare_forecast(_daily(), {"horizon_days": 30})


def test_missing_balance_is_never_filled_with_zero():
    with pytest.raises(DataValidationError):
        RiskService().run(ForecastResult("U", 1500.0, _daily(projected_balance=[1500, None, 1300]),
                                         {}, "test"), RESERVE)


def test_forecast_and_profile_user_must_match():
    with pytest.raises(DataValidationError):
        RiskService().run(forecast(DIP, user="U001"), RESERVE, user_id="U002")


# --- reserve policy ---

def test_missing_reserve_uses_configured_default_with_warning():
    reserve, source, warnings = resolve_reserve(None, CFG)
    assert reserve == 1000.0 and source == "config_default" and warnings
    res = RiskService().run(forecast(DIP), np.nan)
    assert res.reserve_source == "config_default" and res.warnings


def test_missing_reserve_is_an_error_when_no_default():
    with pytest.raises(DataValidationError):
        resolve_reserve(None, cfg_with(default_minimum_reserve=None))


@pytest.mark.parametrize("bad", [-1, "abc", float("inf")])
def test_invalid_reserve_is_an_error(bad):
    with pytest.raises(DataValidationError):
        resolve_reserve(bad, CFG)


def test_zero_reserve_only_negative_balances_breach():
    res = RiskService().run(forecast([100, 50, -20, 30]), 0)
    assert res.breach_days == 1 and res.status == "CRITICAL" and res.warnings
    assert res.components["shortfall"].value == pytest.approx(1.0)   # 20 / floor 1 -> clipped


# --- explanations and recommendations ---

def test_no_breach_explanation_uses_real_values():
    res = RiskService().run(forecast([3000, 2500, 2800]), RESERVE)
    assert "stays above" in res.explanation and "$1,000" in res.explanation
    assert "$2,500" in res.explanation and "2026-01-02" in res.explanation
    assert res.recommendations and "No action needed" in res.recommendations[0]


def test_temporary_breach_explanation():
    res = RiskService().run(forecast(DIP), RESERVE)
    for fact in ("2026-01-03", "$700", "$300", "2 of the next 10 days", "recover", "2026-01-05"):
        assert fact in res.explanation
    assert any("temporary" in r for r in res.recommendations)


def test_persistent_breach_explanation():
    res = RiskService().run(forecast([1500, 1200, 900, 800]), RESERVE)
    assert "does not recover" in res.explanation and "2026-01-04" in res.explanation
    assert any("not projected to recover" in r for r in res.recommendations)


def test_already_below_reserve_explanation():
    res = RiskService().run(forecast([400, 300, 200], current=500.0), RESERVE)
    assert "already below" in res.explanation and "$500" in res.explanation


def test_multiple_breach_explanation():
    res = RiskService().run(forecast([1500, 900, 800, 1500, 1500, 950, 1500, 1500]), RESERVE)
    assert "2 separate periods" in res.explanation
    assert "2026-01-02 to 2026-01-03" in res.explanation and "2026-01-06" in res.explanation


def test_no_bill_is_mentioned_without_bill_data():
    res = RiskService().run(forecast(DIP), RESERVE)
    assert res.upcoming_obligation is None
    assert "bill" not in res.explanation.lower() and "scheduled" not in res.explanation.lower()


def test_named_bill_comes_from_the_schedule():
    schedule = pd.DataFrame({
        "schedule_id": ["S1", "S2", "S3"], "user_id": ["U_TEST", "U_TEST", "OTHER"],
        "schedule_type": ["upcoming_bill", "upcoming_bill", "upcoming_bill"],
        "description": ["Rent Payment", "Phone", "Not mine"],
        "scheduled_date": pd.to_datetime(["2026-01-02", "2026-01-08", "2026-01-01"]),
        "expected_amount": [500.0, 60.0, 9999.0], "is_active": [True, True, True]})
    res = RiskService().run(forecast(DIP), RESERVE, schedule=schedule)
    ob = res.upcoming_obligation
    # only bills on/before the first breach (2026-01-03) for this user count
    assert (ob.description, ob.amount, ob.date) == ("Rent Payment", 500.0, "2026-01-02")
    assert "Rent Payment of $500 due on 2026-01-02" in res.explanation


def test_bill_amount_from_stage_3_column_without_schedule():
    res = RiskService().run(forecast(DIP, scheduled_outflow=[0, 450.0] + [0] * 8), RESERVE)
    assert res.upcoming_obligation.amount == 450.0 and res.upcoming_obligation.description is None
    assert "scheduled payment of $450" in res.explanation


def test_recovery_reason_mentions_scheduled_income_only_when_present():
    with_income = RiskService().run(
        forecast(DIP, scheduled_inflow=[0, 0, 0, 0, 2400.0, 0, 0, 0, 0, 0]), RESERVE)
    assert any("scheduled income of $2,400" in r for r in with_income.recommendations)
    without = RiskService().run(forecast(DIP), RESERVE)
    assert not any("income" in r for r in without.recommendations)


# --- evaluation properties ---

def test_score_is_monotonic_in_every_driver():
    assert all(monotonicity_checks(config=CFG).values())


def test_shortfall_weight_sensitivity_moves_score():
    df = weight_sensitivity(simulated_path(DIP), RESERVE, "shortfall", grid=(0.0, 1.0), config=CFG)
    assert df["score"].iloc[1] == pytest.approx(30.0)        # all weight on depth 0.3


def test_deterministic_for_identical_inputs():
    a = asdict(RiskService().run(forecast(DIP), RESERVE))
    b = asdict(RiskService().run(forecast(DIP), RESERVE))
    assert a == b


# --- integration with the real Stage 3 output ---

@pytest.fixture(scope="module")
def pipeline():
    # Real Stage 3 forecasts (configured baseline, since tests do not need a saved model)
    return InferencePipeline(stage_pipeline=StagePipeline(ForecastService(load_model=False)))


@pytest.mark.parametrize("user", ["U001", "U002", "U026", "U037"])
def test_stage_4_consumes_stage_3_output(pipeline, user):
    ctx = pipeline.run(user)
    daily, risk = ctx.forecast.daily, ctx.risk
    reserve = float(pipeline.profile(user)["minimum_reserve"])
    assert risk.required_reserve == reserve and risk.reserve_source == "profile"
    assert risk.forecast_horizon_days == len(daily) == ctx.forecast.summary["horizon_days"]
    assert risk.minimum_projected_balance == ctx.forecast.summary["minimum_projected_balance"]
    assert risk.minimum_balance_date == ctx.forecast.summary["minimum_balance_date"]
    assert risk.breach_days == int((daily["projected_balance"] < reserve).sum())
    assert risk.negative_balance == bool((daily["projected_balance"] < 0).any())
    if risk.negative_balance:
        assert risk.status == "CRITICAL"
    if risk.upcoming_obligation:   # a real bill, matching Stage 3's scheduled_outflow that day
        day = daily[daily["date"] == pd.Timestamp(risk.upcoming_obligation.date)]
        assert risk.upcoming_obligation.amount <= float(day["scheduled_outflow"].sum()) + 0.01
    json.dumps(asdict(risk))                                  # serialisable as-is


def test_risk_api(pipeline, monkeypatch):
    monkeypatch.setattr(dependencies, "get_pipeline", lambda: pipeline)
    dependencies.get_context.cache_clear()
    try:
        client = TestClient(app)
        body = client.get("/api/v1/risk/U026").json()
        assert body["status"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
        assert set(body["components"]) == {"shortfall", "duration", "proximity", "volatility"}
        assert sum(c["contribution"] for c in body["components"].values()) == \
            pytest.approx(body["score"], abs=0.05)
        assert client.get("/api/v1/overview/U026").json()["risk"]["status"] == body["status"]
        assert client.get("/api/v1/risk/NOPE").status_code == 404
    finally:
        dependencies.get_context.cache_clear()
