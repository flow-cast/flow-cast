"""Evaluation of the rule-based risk score (used by scripts/evaluate_risk.py and the notebooks).

Stage 4 has no labels to train against, so the score is evaluated for the properties it must
have: monotonic in each driver, bounded in [0, 100], thresholds and the negative-balance rule
applied exactly, plus weight sensitivity and a backtest on real historical balance paths.

Paths built here by `simulated_path` are clearly synthetic scenarios for property checks; they
are never presented as project data.
"""
import numpy as np
import pandas as pd

from flow_cast.stages.stage_2_insights.reserve_pressure import daily_closing_balance
from flow_cast.stages.stage_3_forecasting.schemas import ForecastResult
from flow_cast.stages.stage_4_risk.breach_detection import detect_breaches
from flow_cast.stages.stage_4_risk.config import COMPONENTS, load_risk_config
from flow_cast.stages.stage_4_risk.risk_scoring import compute_components, weighted_score
from flow_cast.stages.stage_4_risk.thresholds import classify


def simulated_path(balances, start: str = "2026-01-01") -> pd.DataFrame:
    """A labelled synthetic projected-balance path (date, projected_balance, forecasted_net_cashflow)."""
    values = np.asarray(balances, dtype=float)
    return pd.DataFrame({"date": pd.date_range(start, periods=len(values), freq="D"),
                         "projected_balance": values,
                         "forecasted_net_cashflow": np.diff(values, prepend=values[0])})


def score_path(projected: pd.DataFrame, reserve: float, config: dict | None = None) -> dict:
    """Components, score and status for a validated path (no explanations)."""
    cfg = load_risk_config(config)
    breach = detect_breaches(projected, reserve)
    components = compute_components(projected, reserve, breach, cfg)
    score = round(weighted_score(components, cfg), cfg["score_decimals"])
    status, score_status, overridden = classify(score, breach["negative_balance"], cfg)
    return {**components, "score": score, "status": status, "score_status": score_status,
            "override": overridden, "breach_days": breach["breach_days"],
            "periods": len(breach["periods"]), "max_shortfall": breach["max_shortfall"],
            "negative": breach["negative_balance"], "recovers": breach["recovers_by_end"]}


def summarize_assessments(results: list) -> pd.DataFrame:
    """One row per RiskResult, for distributions and plots."""
    return pd.DataFrame([{
        "user_id": r.user_id, "status": r.status, "score_status": r.score_status, "score": r.score,
        "reserve": r.required_reserve, "minimum_projected_balance": r.minimum_projected_balance,
        "max_shortfall": r.max_shortfall, "breach_days": r.breach_days,
        "breach_periods": len(r.breach_periods), "negative_balance": r.negative_balance,
        "override": r.negative_balance_override_applied, "recovery_expected": r.recovery_expected,
        **{f"{k}_component": c.value for k, c in r.components.items()},
    } for r in results])


def monotonicity_checks(reserve: float = 1000.0, config: dict | None = None) -> dict[str, bool]:
    """Does each driver raise the score when everything else is held fixed? (synthetic paths)"""
    cfg = load_risk_config(config)

    def flat(level, n=30):
        return [level] * n

    def score(path):
        return score_path(simulated_path(path), reserve, cfg)["score"]

    # deeper dip, same length (5 days) and placement
    depth = [score(flat(1500, 10) + flat(1500 - d, 5) + flat(1500, 15)) for d in (600, 800, 1000, 1200)]
    # longer dip, same depth
    duration = [score(flat(1500, 5) + flat(800, n) + flat(1500, 25 - n)) for n in (1, 5, 10, 20)]
    # minimum closer to the reserve without breaching, same shape
    proximity = [score(flat(reserve + h, 30)) for h in (900, 600, 300, 0)]
    # larger oscillation around the same mean, never below the reserve
    volatility = [score([5000 + a * (-1) ** i for i in range(30)]) for a in (0, 200, 500, 900)]
    return {
        "deeper_shortfall_increases_score": bool(np.all(np.diff(depth) >= 0) and depth[-1] > depth[0]),
        "longer_shortfall_increases_score": bool(np.all(np.diff(duration) >= 0) and duration[-1] > duration[0]),
        "closer_minimum_increases_score": bool(np.all(np.diff(proximity) >= 0) and proximity[-1] > proximity[0]),
        "higher_volatility_increases_score": bool(np.all(np.diff(volatility) >= 0) and volatility[-1] > volatility[0]),
    }


def weight_sensitivity(projected: pd.DataFrame, reserve: float, component: str = "shortfall",
                       grid=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), config: dict | None = None) -> pd.DataFrame:
    """Score as one weight varies; the other weights are rescaled proportionally to keep sum = 1."""
    cfg = load_risk_config(config)
    base = cfg["scoring_weights"]
    others = [k for k in COMPONENTS if k != component]
    rest = sum(base[k] for k in others)
    rows = []
    for w in grid:
        weights = {component: w, **{k: (1 - w) * (base[k] / rest if rest else 1 / len(others))
                                    for k in others}}
        res = score_path(projected, reserve, {**cfg, "scoring_weights": weights})
        rows.append({"weight": w, "score": res["score"], "status": res["status"]})
    return pd.DataFrame(rows)


def historical_backtest(transactions: pd.DataFrame, profiles: pd.DataFrame, window: int = 30,
                        step: int = 30, config: dict | None = None) -> pd.DataFrame:
    """Apply the scoring rule to *actual* 30-day checking-balance paths (no forecast involved).

    Uses Stage 2's checking-account closing balance, so it shows how the rule classifies real
    trajectories from this dataset, window by window.
    """
    cfg = load_risk_config(config)
    reserves = profiles.set_index("user_id")["minimum_reserve"]
    rows = []
    for user_id, history in transactions.groupby("user_id"):
        checking = profiles.loc[profiles["user_id"] == user_id, "checking_account_id"]
        if "account_id" in history.columns and not checking.empty:
            history = history[history["account_id"] == checking.iloc[0]]
        balances = daily_closing_balance(history)
        reserve = float(reserves.get(user_id, np.nan))
        if balances.empty or np.isnan(reserve):
            continue
        for start in range(0, len(balances) - window + 1, step):
            chunk = balances.iloc[start:start + window]
            path = pd.DataFrame({"date": chunk.index, "projected_balance": chunk.to_numpy(),
                                 "forecasted_net_cashflow": chunk.diff().fillna(0).to_numpy()})
            rows.append({"user_id": user_id, "window_start": chunk.index[0],
                         **score_path(path, reserve, cfg)})
    return pd.DataFrame(rows)


def assess_forecasts(service, forecasts: list[ForecastResult], reserves: dict,
                     schedule: pd.DataFrame | None = None) -> list:
    """Run the real RiskService over Stage 3 forecasts."""
    return [service.run(f, reserves[f.user_id], schedule=schedule, user_id=f.user_id)
            for f in forecasts]


def evaluation_forecast_service(data: dict[str, pd.DataFrame]):
    """Stage 3 service with the real model: the saved artifact if there is one, otherwise the
    configured model fitted in memory on the same training frame (nothing is written to disk).

    Returns (service, description of where the model came from).
    """
    from flow_cast.stages.stage_3_forecasting.forecast_features import feature_columns
    from flow_cast.stages.stage_3_forecasting.model import build_model, display_name
    from flow_cast.stages.stage_3_forecasting.service import ForecastService
    from flow_cast.stages.stage_3_forecasting.target import TARGET
    from flow_cast.stages.stage_3_forecasting.train import prepare_training_frame

    service = ForecastService()
    if service.model is not None:
        return service, f"saved artifact ({service.metadata['model_name']})"
    frame = prepare_training_frame(data)
    service.model = build_model(config=service.config).fit(frame[feature_columns(service.config)],
                                                           frame[TARGET])
    service.metadata = {"model_name": display_name(service.config["model"]["selected"]),
                        "target": TARGET}
    return service, f"in-memory fit ({service.metadata['model_name']}; no saved artifact found)"
