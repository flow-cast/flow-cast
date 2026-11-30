"""Train the forecasting model: chronological split, baselines first, then candidates.

One pooled model is trained across all users. Per-user level and volatility reach the
model through lagged per-user statistics; user_id itself is not an input. About 600
labelled days per user is too little to fit 40 separate boosted models.

Test protocol: every test row is predicted from features that stop 30 days before
that row (a rolling >= 30-day-ahead forecast). Model parameters are fitted on rows
before the test window only.
"""
import pandas as pd

from flow_cast.common.logging import get_logger
from flow_cast.common.paths import load_config, project_path
from flow_cast.common.utils import save_json
from flow_cast.data.splitter import chronological_split
from flow_cast.models.model_metadata import build_feature_schema, build_metadata
from flow_cast.models.model_registry import save_artifacts
from flow_cast.stages.stage_3_forecasting.baseline import (
    BASELINE_COLUMNS,
    REFERENCE,
    REQUIRED_BASELINES,
    baseline_predict,
)
from flow_cast.stages.stage_3_forecasting.evaluation import (
    evaluate_predictions,
    improvement_pct,
    relative_score,
)
from flow_cast.stages.stage_3_forecasting.forecast_features import (
    build_forecast_features,
    feature_columns,
)
from flow_cast.stages.stage_3_forecasting.historical_cashflow import build_historical_cashflow
from flow_cast.stages.stage_3_forecasting.model import build_model, candidate_names, display_name
from flow_cast.stages.stage_3_forecasting.scheduled_cashflow import build_scheduled_daily
from flow_cast.stages.stage_3_forecasting.target import TARGET

logger = get_logger(__name__)


def prepare_training_frame(
    cleaned: dict[str, pd.DataFrame], config: dict | None = None,
) -> pd.DataFrame:
    config = config or load_config("model_config")
    daily = build_historical_cashflow(cleaned["transactions"])
    scheduled = build_scheduled_daily(cleaned["schedule"], daily["date"].max())
    feats = build_forecast_features(daily, scheduled, cleaned["user_profiles"], config=config)
    # Drop warm-up rows without full lagged history (same rows for baselines and models).
    frame = feats.dropna(subset=feature_columns(config) + [TARGET]).reset_index(drop=True)
    logger.info("feature frame: %d rows (%d warm-up rows dropped)", len(frame),
                len(feats) - len(frame))
    return frame


def split_train_test(frame: pd.DataFrame, config: dict | None = None):
    cfg = (config or load_config("model_config"))["forecast"]
    return chronological_split(frame, cfg["test_days"], min_train_days=cfg["min_train_days"])


def score_baselines(test: pd.DataFrame, config: dict | None = None) -> dict[str, dict]:
    return {
        name: evaluate_predictions(test, test[TARGET], baseline_predict(test, name, config))
        for name in [REFERENCE, *BASELINE_COLUMNS]
    }


def fit_and_score(
    name: str, train: pd.DataFrame, test: pd.DataFrame, config: dict,
    columns: list[str] | None = None,
):
    """Return (fitted model, test predictions, metrics)."""
    columns = columns or feature_columns(config)
    model = build_model(name, config).fit(train[columns], train[TARGET])
    predicted = pd.Series(model.predict(test[columns]), index=test.index)
    return model, predicted, evaluate_predictions(test, test[TARGET], predicted)


def build_report(metrics: dict[str, dict], selected: str) -> dict:
    """Add relative scores and improvement figures to the raw metrics."""
    reference_mae = metrics[REFERENCE]["mae"]
    best = min(BASELINE_COLUMNS, key=lambda k: metrics[k]["mae"])
    best_required = min(REQUIRED_BASELINES, key=lambda k: metrics[k]["mae"])
    for m in metrics.values():
        m["relative_score"] = relative_score(m["mae"], reference_mae)
        m["improvement_vs_best_baseline_pct"] = improvement_pct(metrics[best]["mae"], m["mae"])
    beats = metrics[selected]["mae"] < metrics[best]["mae"]
    return {
        "metrics": metrics,
        "selected_model": selected,
        "best_baseline": best,
        "best_required_baseline": best_required,
        "selected_beats_best_baseline": bool(beats),
        "improvement_mae_pct": improvement_pct(metrics[best]["mae"], metrics[selected]["mae"]),
        "improvement_rmse_pct": improvement_pct(metrics[best]["rmse"], metrics[selected]["rmse"]),
        "improvement_vs_best_required_baseline_mae_pct": improvement_pct(
            metrics[best_required]["mae"], metrics[selected]["mae"]),
        "relative_score_definition":
            f"max(0, 100 * (1 - MAE_approach / MAE_{REFERENCE})); not an accuracy",
    }


def train_forecasting_model(
    cleaned: dict[str, pd.DataFrame], save: bool = True, config: dict | None = None,
) -> dict:
    config = config or load_config("model_config")
    columns = feature_columns(config)
    data = prepare_training_frame(cleaned, config)
    train, test = split_train_test(data, config)
    logger.info("train rows=%d (<= %s) test rows=%d", len(train), train["date"].max().date(),
                len(test))

    metrics = score_baselines(test, config)   # baselines first
    for name in candidate_names(config):
        metrics[name] = fit_and_score(name, train, test, config)[2]

    selected = config["model"]["selected"]
    report = build_report(metrics, selected)
    report["split"] = {
        "train_start": str(train["date"].min().date()),
        "train_end": str(train["date"].max().date()),
        "test_start": str(test["date"].min().date()),
        "test_end": str(test["date"].max().date()),
        "train_rows": len(train), "test_rows": len(test),
        "users": int(test["user_id"].nunique()),
    }
    if not report["selected_beats_best_baseline"]:
        logger.warning("WARNING: %s does NOT beat the strongest baseline (%s) on test MAE",
                       selected, report["best_baseline"])

    if save:
        # Metrics come from the train-only fit above. The production model is then
        # refitted on all labelled history.
        final = build_model(selected, config).fit(data[columns], data[TARGET])
        metadata = build_metadata(display_name(selected), selected, config, report, data)
        save_artifacts(final, build_feature_schema(columns, config), metadata, report,
                       config["artifacts"])
        save_json(report, project_path(config["evaluation"]["report_dir"])
                  / "model_comparison.json")
    return report
