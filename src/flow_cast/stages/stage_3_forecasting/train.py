"""Train the forecasting model: chronological split, baselines first, then candidates."""
import pandas as pd

from flow_cast.common.logging import get_logger
from flow_cast.common.paths import load_config, project_path
from flow_cast.common.utils import save_json
from flow_cast.data.splitter import chronological_split
from flow_cast.models.model_metadata import build_metadata
from flow_cast.models.model_registry import save_artifacts
from flow_cast.stages.stage_3_forecasting.baseline import BASELINE_COLUMNS, baseline_predict
from flow_cast.stages.stage_3_forecasting.evaluation import evaluate_forecast
from flow_cast.stages.stage_3_forecasting.forecast_features import TARGET, build_forecast_features, feature_columns
from flow_cast.stages.stage_3_forecasting.historical_cashflow import build_historical_cashflow
from flow_cast.stages.stage_3_forecasting.model import build_model, candidate_names
from flow_cast.stages.stage_3_forecasting.scheduled_cashflow import build_scheduled_daily

logger = get_logger(__name__)


def prepare_training_frame(cleaned: dict[str, pd.DataFrame]) -> pd.DataFrame:
    daily = build_historical_cashflow(cleaned["transactions"])
    scheduled = build_scheduled_daily(cleaned["schedule"], daily["date"].max())
    feats = build_forecast_features(daily, scheduled, cleaned["user_profiles"])
    # Drop warm-up rows where lagged features do not exist yet (same rows for baselines and models).
    return feats.dropna(subset=feature_columns() + [TARGET]).reset_index(drop=True)


def _score(test: pd.DataFrame, variable_pred: pd.Series) -> dict:
    frame = test[["user_id", "date"]].copy()
    frame["actual"] = test["net_cashflow"]
    frame["pred"] = test["scheduled_net"] + variable_pred
    return evaluate_forecast(frame, "actual", "pred")


def train_forecasting_model(cleaned: dict[str, pd.DataFrame], save: bool = True) -> dict:
    cfg, model_cfg = load_config("forecasting_config"), load_config("model_config")
    cols = feature_columns(cfg)
    data = prepare_training_frame(cleaned)
    train, test = chronological_split(
        data, cfg["train_test"]["test_days"], min_train_days=cfg["train_test"]["min_train_days"]
    )
    logger.info("train rows=%d (<= %s) test rows=%d", len(train), train["date"].max().date(), len(test))

    metrics = {f"baseline:{m}": _score(test, baseline_predict(test, m)) for m in BASELINE_COLUMNS}
    fitted = {}
    for name in candidate_names(model_cfg):
        model = build_model(name, model_cfg).fit(train[cols], train[TARGET])
        fitted[name] = model
        metrics[name] = _score(test, pd.Series(model.predict(test[cols]), index=test.index))

    selected = model_cfg["selected_model"]
    best_baseline = min((k for k in metrics if k.startswith("baseline:")), key=lambda k: metrics[k]["mae"])
    beats = metrics[selected]["mae"] < metrics[best_baseline]["mae"]
    if not beats:
        logger.warning("Selected model %s does not beat %s on MAE", selected, best_baseline)
    report = {"metrics": metrics, "selected_model": selected, "best_baseline": best_baseline,
              "selected_beats_best_baseline": bool(beats),
              "split": {"train_end": str(train["date"].max().date()),
                        "test_start": str(test["date"].min().date()), "test_end": str(test["date"].max().date())}}

    if save:
        # Refit the selected model on all labelled history for production use.
        final = build_model(selected, model_cfg).fit(data[cols], data[TARGET])
        meta = build_metadata(selected, report, cols, cfg)
        save_artifacts(final, final[:-1], meta, report, {"forecasting": cfg, "model": model_cfg})
        save_json(report, project_path(model_cfg["evaluation"]["report_dir"]) / "model_comparison.json")
    return report
