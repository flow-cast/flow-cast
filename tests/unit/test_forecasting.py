"""Stage 3: leakage, target construction, financial identities, schedule projection and API."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from flow_cast.api import dependencies
from flow_cast.api.main import app
from flow_cast.api.routes import forecasting as forecast_route
from flow_cast.common.exceptions import (
    FeatureSchemaError,
    InsufficientHistoryError,
    ModelNotFoundError,
)
from flow_cast.common.paths import load_config
from flow_cast.data.loader import load_all
from flow_cast.models.model_loader import load_forecasting_model
from flow_cast.pipeline.inference_pipeline import InferencePipeline
from flow_cast.pipeline.stage_pipeline import StagePipeline
from flow_cast.preprocessing.pipeline import preprocess_datasets
from flow_cast.stages.stage_3_forecasting.balance_projection import project_balance
from flow_cast.stages.stage_3_forecasting.forecast_features import (
    build_forecast_features,
    feature_columns,
)
from flow_cast.stages.stage_3_forecasting.historical_cashflow import build_historical_cashflow
from flow_cast.stages.stage_3_forecasting.model import build_model
from flow_cast.stages.stage_3_forecasting.predict import build_inference_frame, derive_cashflows
from flow_cast.stages.stage_3_forecasting.scheduled_cashflow import (
    build_scheduled_daily,
    project_schedule,
)
from flow_cast.stages.stage_3_forecasting.service import ForecastService
from flow_cast.stages.stage_3_forecasting.target import TARGET
from flow_cast.stages.stage_3_forecasting.train import prepare_training_frame, split_train_test

USER = "U001"
CASH = ["income", "refunds", "expenses", "net_cashflow"]


@pytest.fixture(scope="module")
def data():
    return preprocess_datasets(load_all())


@pytest.fixture(scope="module")
def daily(data):
    return build_historical_cashflow(data["transactions"])


def _features(data, daily, horizon=0):
    user = daily[daily["user_id"] == USER]
    through = user["date"].max() + pd.Timedelta(days=horizon)
    scheduled = build_scheduled_daily(data["schedule"], through)
    return build_forecast_features(user, scheduled, data["user_profiles"], horizon=horizon)


@pytest.mark.parametrize("position", [200, 424, 500, 729])
def test_features_ignore_everything_inside_the_30_day_boundary(data, daily, position):
    user = daily[daily["user_id"] == USER].reset_index(drop=True)
    changed = user.copy()
    changed.loc[position - 29:, CASH] = 1e6   # every day after t - 30
    cols = feature_columns()
    before = _features(data, user).loc[position, cols]
    after = _features(data, changed).loc[position, cols]
    pd.testing.assert_series_equal(before, after)


def test_features_do_use_the_boundary_day(data, daily):
    user = daily[daily["user_id"] == USER].reset_index(drop=True)
    changed = user.copy()
    changed.loc[500 - 30, CASH] = 1e6
    assert _features(data, changed).loc[500, "variable_net_lag_30"] != \
        _features(data, user).loc[500, "variable_net_lag_30"]


def test_weekday_and_day_of_month_means_respect_their_boundaries(data, daily):
    user = daily[daily["user_id"] == USER].reset_index(drop=True)
    for position in range(300, 500):   # covers February, where a month is only 28 days
        changed = user.copy()
        changed.loc[position - 34:, CASH] = 1e6
        base, new = _features(data, user), _features(data, changed)
        assert new.loc[position, "variable_net_dow_mean"] == \
            base.loc[position, "variable_net_dow_mean"]
        if position % 20 == 0:
            changed = user.copy()
            changed.loc[position - 29:, CASH] = 1e6
            assert _features(data, changed).loc[position, "variable_net_dom_mean"] == \
                base.loc[position, "variable_net_dom_mean"]


def test_training_and_inference_features_are_identical(data, daily):
    """The last 30 observed days, rebuilt as 'future' rows, must give the same features."""
    user = daily[daily["user_id"] == USER]
    cut = user["date"].max() - pd.Timedelta(days=30)
    inferred = build_inference_frame(user[user["date"] <= cut], data["schedule"],
                                     data["user_profiles"], USER, 30)
    trained = _features(data, user)
    trained = trained[trained["date"] > cut].reset_index(drop=True)
    cols = [c for c in feature_columns() if not c.startswith("scheduled")]
    pd.testing.assert_frame_equal(inferred[cols], trained[cols], check_dtype=False)


def test_target_is_actual_minus_scheduled(data, daily):
    f = _features(data, daily)
    np.testing.assert_allclose(
        f[TARGET], f["net_cashflow"] - (f["scheduled_inflow"] - f["scheduled_outflow"]))


def test_transfers_are_excluded_from_net_cashflow(daily):
    assert daily["transfers"].sum() > 0
    np.testing.assert_allclose(
        daily["net_cashflow"], daily["income"] + daily["refunds"] - daily["expenses"])


def test_split_is_chronological_with_90_test_days(data):
    train, test = split_train_test(prepare_training_frame(data))
    assert (test.groupby("user_id")["date"].nunique() == 90).all()
    assert (train.groupby("user_id")["date"].max()
            < test.groupby("user_id")["date"].min()).all()


def test_feature_list_has_no_identifiers_or_same_day_actuals():
    assert not set(feature_columns()) & {"user_id", "date", TARGET, *CASH}


def test_derivation_matches_the_readme_example():
    out = derive_cashflows(pd.Series([pd.Timestamp("2026-12-01")]), pd.Series([1000.0]),
                           pd.Series([600.0]), pd.Series([-150.0]))
    row = project_balance(out, 2500.0).iloc[0]
    assert (row["forecasted_inflow"], row["forecasted_outflow"]) == (1000.0, 750.0)
    assert (row["forecasted_net_cashflow"], row["projected_balance"]) == (250.0, 2750.0)
    assert row["expected_outflow"] == 600.0


def _schedule(dates, kind="upcoming_bill"):
    return pd.DataFrame({"user_id": USER, "schedule_type": kind, "description": "Rent",
                         "scheduled_date": pd.to_datetime(dates), "expected_amount": 900.0})


def test_schedule_projection_continues_monthly_and_clips_month_end():
    out = project_schedule(_schedule(["2025-12-31", "2026-01-31"]), "2026-03-31")
    assert list(out["scheduled_date"].dt.strftime("%m-%d"))[2:] == ["02-28", "03-31"]


def test_schedule_projection_skips_one_off_and_stopped_items():
    one_off = _schedule(["2025-12-01"])
    assert len(project_schedule(one_off, "2026-03-01")) == 1
    stopped = pd.concat([_schedule(["2025-01-01", "2025-02-01"]),
                         _schedule(["2025-11-15", "2025-12-15"]).assign(description="Pay")])
    projected = project_schedule(stopped, "2026-01-31")
    assert (projected["description"] == "Rent").sum() == 2


# --- service and API (a model is fitted in memory; no artifacts are needed) ---

@pytest.fixture(scope="module")
def service(data):
    cfg = load_config("model_config")
    frame = prepare_training_frame(data)
    svc = ForecastService(load_model=False)
    svc.model = build_model(config=cfg).fit(frame[feature_columns()], frame[TARGET])
    svc.metadata = {"model_name": "HistGradientBoostingRegressor", "target": TARGET,
                    "trained_at": "2026-01-01T00:00:00+00:00", "data_through": "2025-12-30"}
    return svc


@pytest.fixture(scope="module")
def pipeline(service):
    return InferencePipeline(stage_pipeline=StagePipeline(forecast_service=service))


@pytest.fixture
def client(pipeline, monkeypatch):
    monkeypatch.setattr(forecast_route, "get_pipeline", lambda: pipeline)
    dependencies.get_context.cache_clear()
    return TestClient(app)


def test_post_forecast_is_internally_consistent(client):
    res = client.post("/api/v1/forecast", json={"user_id": USER, "forecast_days": 30})
    assert res.status_code == 200
    body = res.json()
    days = pd.DataFrame(body["daily_forecast"])
    assert len(days) == 30 and days["date"].iloc[0] == "2025-12-31"
    cent = {"rtol": 0, "atol": 0.006}
    np.testing.assert_allclose(
        days["forecasted_net_cashflow"],
        days["scheduled_inflow"] - days["scheduled_outflow"] + days["predicted_variable_net"],
        **cent)
    np.testing.assert_allclose(
        days["forecasted_net_cashflow"],
        days["forecasted_inflow"] - days["forecasted_outflow"], **cent)
    np.testing.assert_allclose(
        days["projected_balance"],
        body["current_balance"] + days["forecasted_net_cashflow"].cumsum(), **cent)
    assert body["summary"]["ending_projected_balance"] == days["projected_balance"].iloc[-1]
    assert days["scheduled_outflow"].sum() > 0   # schedule projected past its last date
    assert body["model"]["target"] == TARGET


def test_get_matches_post_and_short_horizon(client):
    post = client.post("/api/v1/forecast", json={"user_id": USER, "forecast_days": 7}).json()
    get = client.get(f"/api/v1/forecast/{USER}?forecast_days=7").json()
    assert post == get and len(get["daily_forecast"]) == 7


@pytest.mark.parametrize("payload", [{}, {"user_id": ""}, {"user_id": USER, "forecast_days": 0},
                                     {"user_id": USER, "forecast_days": 31},
                                     {"user_id": USER, "extra": 1}])
def test_invalid_requests_return_400(client, payload):
    assert client.post("/api/v1/forecast", json=payload).status_code == 400


def test_unknown_user_returns_404(client):
    assert client.get("/api/v1/forecast/NOPE").status_code == 404


def test_insufficient_history_raises(service, data, daily):
    short = daily[daily["user_id"] == USER].tail(100)
    with pytest.raises(InsufficientHistoryError):
        service.run(USER, short, data["schedule"], data["user_profiles"], 100.0)


def test_minimum_history_is_enough_for_complete_features(data, daily):
    minimum = load_config("model_config")["forecast"]["min_history_days"]
    short = daily[daily["user_id"] == USER].head(minimum)
    future = build_inference_frame(short, data["schedule"], data["user_profiles"], USER, 30)
    assert not future[feature_columns()].isna().any().any()


def test_missing_model_is_an_error_not_a_fabricated_forecast(client, pipeline, monkeypatch):
    broken = ForecastService(load_model=False)
    broken.model_error = ModelNotFoundError("no model")
    monkeypatch.setattr(pipeline.stages, "stage3", broken)
    res = client.get(f"/api/v1/forecast/{USER}")
    assert res.status_code == 500 and res.json()["error"] == "ModelNotFoundError"


def test_feature_schema_mismatch_is_rejected(tmp_path):
    paths = {k: str(tmp_path / k) for k in
             ("model_path", "feature_schema_path", "metadata_path")}
    for path in paths.values():
        (tmp_path / path).write_text('{"features": ["something_else"]}')
    with pytest.raises(FeatureSchemaError):
        load_forecasting_model(feature_columns(), {"artifacts": paths})


def test_stage_4_runs_on_the_new_forecast_columns(pipeline):
    ctx = pipeline.run(USER)
    assert ctx.risk.status and ctx.forecast.summary["horizon_days"] == 30
