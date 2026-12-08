"""Evaluate Stage 4 (Risk Status) across all users.

Usage:  python scripts/evaluate_risk.py
Writes: reports/model_evaluation/risk_evaluation.json and reports/figures/stage_4_risk/*.png

Forecasts come from the real Stage 3 model (the saved artifact, or the configured model fitted
in memory when none is saved; nothing is written to artifacts/). The score is a configured
formula, not a trained model, so it is evaluated for its required properties instead of
accuracy against labels.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from flow_cast.common.constants import RISK_STATUSES
from flow_cast.common.paths import project_path
from flow_cast.common.utils import save_json
from flow_cast.data.loader import load_all
from flow_cast.preprocessing.pipeline import preprocess_datasets
from flow_cast.stages.stage_3_forecasting.historical_cashflow import (
    build_historical_cashflow,
    current_balances,
)
from flow_cast.stages.stage_4_risk import charts
from flow_cast.stages.stage_4_risk.config import COMPONENTS, load_risk_config
from flow_cast.stages.stage_4_risk.evaluation import (
    assess_forecasts,
    evaluation_forecast_service,
    historical_backtest,
    monotonicity_checks,
    summarize_assessments,
    weight_sensitivity,
)
from flow_cast.stages.stage_4_risk.input_validation import prepare_forecast
from flow_cast.stages.stage_4_risk.service import RiskService

FIGURES = project_path("reports/figures/stage_4_risk")


def _save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=120)
    plt.close(fig)


def forecasts_for_all_users(data: dict) -> tuple[list, str]:
    service, source = evaluation_forecast_service(data)
    daily = build_historical_cashflow(data["transactions"])
    balances = current_balances(data["transactions"])
    profiles = data["user_profiles"]
    forecasts = [service.run(u, daily, data["schedule"], profiles, float(balances[u]))
                 for u in sorted(profiles["user_id"]) if u in balances]
    return forecasts, source


def status_counts(series: pd.Series) -> dict:
    return {s: int((series == s).sum()) for s in RISK_STATUSES}


def main() -> None:
    cfg = load_risk_config()
    data = preprocess_datasets(load_all())
    forecasts, model_source = forecasts_for_all_users(data)
    reserves = data["user_profiles"].set_index("user_id")["minimum_reserve"].to_dict()

    results = assess_forecasts(RiskService(cfg), forecasts, reserves, data["schedule"])
    summary = summarize_assessments(results)
    by_user = {f.user_id: f for f in forecasts}

    # Volatility basis comparison (configurable; projected_balance is the specification)
    alt = {**cfg, "volatility_basis": "net_cashflow"}
    alt_summary = summarize_assessments(assess_forecasts(RiskService(alt), forecasts, reserves))

    # Weight sensitivity on the user with a partial (not all-horizon) breach and the most
    # breach days, else the user whose score is closest to the middle of the scale.
    partial = summary[(summary["breach_days"] > 0) & (summary["breach_days"] < 30)]
    pick = (partial.sort_values("breach_days").iloc[-1] if not partial.empty
            else summary.iloc[(summary["score"] - 50).abs().argsort().iloc[0]])
    projected, _ = prepare_forecast(by_user[pick["user_id"]].daily)
    sensitivity = {c: weight_sensitivity(projected, pick["reserve"], c, config=cfg)
                   for c in COMPONENTS}

    backtest = historical_backtest(data["transactions"], data["user_profiles"], config=cfg)

    report = {
        "forecast_model": model_source,
        "users": len(summary),
        "status_distribution": status_counts(summary["status"]),
        "score_status_distribution": status_counts(summary["score_status"]),
        "negative_balance_users": int(summary["negative_balance"].sum()),
        "override_applied_users": int(summary["override"].sum()),
        "users_with_breach": int((summary["breach_days"] > 0).sum()),
        "users_breached_from_day_1": int(sum(1 for r in results if r.breach_periods
                                             and r.breach_periods[0].start_date
                                             == by_user[r.user_id].daily["date"].iloc[0]
                                             .strftime("%Y-%m-%d"))),
        "users_recovering": int(summary["recovery_expected"].sum()),
        "users_with_multiple_breach_periods": int((summary["breach_periods"] > 1).sum()),
        "score": summary["score"].describe().round(2).to_dict(),
        "component_means": {c: round(float(summary[f"{c}_component"].mean()), 4) for c in COMPONENTS},
        "checks": {
            "scores_within_0_100": bool(summary["score"].between(0, 100).all()),
            "negative_balance_always_at_least_critical": bool(
                (summary.loc[summary["negative_balance"], "status"] == "CRITICAL").all()),
            "breach_count_matches_periods": all(
                r.breach_days == sum(p.days for p in r.breach_periods) for r in results),
            **monotonicity_checks(config=cfg),
        },
        "volatility_basis_comparison": {
            "projected_balance_status": status_counts(summary["status"]),
            "net_cashflow_status": status_counts(alt_summary["status"]),
            "users_with_different_status": int((summary["status"] != alt_summary["status"]).sum()),
        },
        "weight_sensitivity": {"user_id": pick["user_id"],
                               **{c: df.to_dict("records") for c, df in sensitivity.items()}},
        "historical_backtest": {
            "windows": len(backtest),
            "status_distribution": status_counts(backtest["status"]),
            "windows_with_breach_pct": round(float((backtest["breach_days"] > 0).mean() * 100), 1),
            "windows_with_negative_pct": round(float(backtest["negative"].mean() * 100), 1),
            "breached_windows_that_recover_pct": round(float(
                backtest.loc[backtest["breach_days"] > 0, "recovers"].mean() * 100), 1),
        },
    }
    save_json(report, project_path("reports/model_evaluation/risk_evaluation.json"))

    # Figures
    examples = {"LOW": None, "temporary breach": None, "persistent breach": None}
    for r in results:
        if r.status == "LOW" and examples["LOW"] is None:
            examples["LOW"] = r
        elif r.breach_days and r.recovery_expected and examples["temporary breach"] is None:
            examples["temporary breach"] = r
        elif r.breach_days and not r.recovery_expected and examples["persistent breach"] is None:
            examples["persistent breach"] = r
    for i, (label, r) in enumerate((k, v) for k, v in examples.items() if v is not None):
        path, _ = prepare_forecast(by_user[r.user_id].daily)
        _save(charts.plot_balance_vs_reserve(
            path, r.required_reserve, f"{r.user_id}: projected balance vs reserve ({label}, "
            f"{r.status}, score {r.score})"), f"01_trajectory_{i + 1}_{label.replace(' ', '_')}.png")
    _save(charts.plot_histogram(summary["minimum_projected_balance"] - summary["reserve"],
                                "Lowest projected balance minus reserve (30-day forecast)",
                                "Headroom at the lowest point ($; < 0 means a breach)",
                                vlines={"reserve": 0}), "02_min_balance_headroom.png")
    _save(charts.plot_histogram(summary["shortfall_component"], "Shortfall depth component",
                                "max shortfall / reserve (clipped to [0, 1])", bins=10),
          "03_shortfall_depth.png")
    _save(charts.plot_histogram(summary["breach_days"], "Days below reserve per user",
                                "Days below reserve (of 30)", bins=range(0, 32, 2)),
          "04_days_below_reserve.png")
    _save(charts.plot_histogram(summary["score"], "Risk score distribution", "Risk score",
                                bins=range(0, 105, 5),
                                vlines={s: t for s, t in cfg["status_thresholds"].items() if t}),
          "05_score_distribution.png")
    _save(charts.plot_status_counts(summary["status"], "Risk status (30-day forecast, all users)"),
          "06_status_distribution.png")
    _save(charts.plot_by_status(summary, "volatility_component",
                                "Projected volatility by risk status", "sigma / reserve (clipped)"),
          "07_volatility_by_status.png")
    _save(charts.plot_weight_sensitivity(sensitivity, f"Weight sensitivity ({pick['user_id']})",
                                         cfg["status_thresholds"]), "08_weight_sensitivity.png")
    _save(charts.plot_status_counts(backtest["status"],
                                    "Rule applied to actual 30-day checking-balance windows"),
          "09_historical_backtest_status.png")

    print(f"forecast model: {model_source}")
    print("status:", report["status_distribution"], "| override applied:",
          report["override_applied_users"])
    print("checks:", report["checks"])
    print("volatility basis:", report["volatility_basis_comparison"])
    print("historical backtest:", report["historical_backtest"])


if __name__ == "__main__":
    main()
