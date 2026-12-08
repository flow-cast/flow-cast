"""Uploaded-CSV forecasting: format adapter, schedule detection, backtest and API."""
import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from flow_cast.api.main import app
from flow_cast.common.exceptions import DataValidationError, InsufficientHistoryError
from flow_cast.common.paths import project_path
from flow_cast.data.upload_adapter import parse_amount, standardize_transactions
from flow_cast.pipeline.stage_pipeline import StagePipeline
from flow_cast.pipeline.upload_pipeline import UploadOptions, backtest, detect_schedule, run_upload

EXAMPLE = project_path("data/sample/new_user_bank_export.csv")
RAW = project_path("data/raw/flow_cast_transactions.csv")


@pytest.fixture(scope="module")
def stages():
    return StagePipeline()


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def _bank_rows(days=200, start="2026-01-01", biweekly=True, seed=0):
    """A minimal bank export: Date, Description, Amount (spending negative), Balance."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range(start, periods=days, freq="D"):
        if biweekly and (d - pd.Timestamp(start)).days % 14 == 1:
            rows.append((d, "PAYROLL CO 1234", 2000.0))
        if d.day == 1:
            rows.append((d, "SUNSET APTS RENT", -1200.0))
        rows.append((d, "CORNER CAFE", -round(float(rng.uniform(5, 40)), 2)))
    df = pd.DataFrame(rows, columns=["Date", "Description", "Amount"])
    df["Balance"] = (3000 + df["Amount"].cumsum()).round(2)
    return df


def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


# ---------------------------------------------------------------- adapter
def test_parse_amount_handles_bank_formats():
    got = parse_amount(pd.Series(["$1,234.50", "(45.00)", "45.00-", "-12", "abc", "  7.5 "]))
    assert got.iloc[:4].tolist() == [1234.5, -45.0, -45.0, -12.0]
    assert np.isnan(got.iloc[4]) and got.iloc[5] == 7.5


def test_bank_export_is_mapped_and_types_inferred():
    df = _bank_rows(days=40)
    tx, report = standardize_transactions(df.iloc[::-1])          # newest first, like banks
    assert report.columns_mapped["transaction_date"] == "Date"
    assert tx["transaction_date"].is_monotonic_increasing
    assert set(tx["transaction_type"]) == {"income", "expense"}
    assert (tx["amount"] > 0).all()
    assert tx.loc[tx["description"].str.contains("RENT"), "category"].eq("Housing").all()
    assert tx["account_id"].str.endswith("CHK").all()
    assert tx["balance_after_transaction"].iloc[-1] == df["Balance"].iloc[-1]
    assert any("newest-first" in i for i in report.inferred)


def test_debit_credit_columns_and_current_balance():
    df = pd.DataFrame({"Posting Date": ["2026-01-01", "2026-01-02", "2026-01-03"],
                       "Memo": ["PAYROLL", "CAFE", "GROCERY"],
                       "Debit": ["", "10.00", "30.00"], "Credit": ["500.00", "", ""]})
    tx, _ = standardize_transactions(df, current_balance=1000.0)
    assert tx["transaction_type"].tolist() == ["income", "expense", "expense"]
    # balances rebuilt backwards from today's balance
    assert tx["balance_after_transaction"].tolist() == [1040.0, 1030.0, 1000.0]


def test_signless_amounts_without_type_are_rejected():
    df = pd.DataFrame({"date": ["2026-01-01"], "description": ["x"], "amount": ["5"],
                       "balance": ["1"]})
    with pytest.raises(DataValidationError, match="money in"):
        standardize_transactions(df)


def test_missing_balance_needs_current_balance():
    df = _bank_rows(days=10).drop(columns="Balance")
    with pytest.raises(DataValidationError, match="current_balance"):
        standardize_transactions(df)


def test_multi_user_file_needs_user_id():
    raw = pd.read_csv(RAW, dtype=str)
    two = raw[raw["user_id"].isin(["U001", "U002"])]
    with pytest.raises(DataValidationError, match="pass user_id"):
        standardize_transactions(two)
    tx, report = standardize_transactions(two, user_id="U002")
    assert set(tx["user_id"]) == {"U002"} and report.rows_dropped
    # training-format files keep their own types, categories and checking-account filter
    assert tx["account_id"].str.endswith("CHK").all()
    assert set(tx["transaction_type"]) <= {"expense", "income", "refund", "transfer_in", "transfer_out"}


# ---------------------------------------------------------------- schedule
def test_biweekly_pay_is_projected_every_14_days():
    tx, _ = standardize_transactions(_bank_rows(days=200))
    schedule, summary = detect_schedule(tx)
    pay = next(i for i in summary if i["schedule_type"] == "expected_income")
    assert pay["cadence"] == "biweekly" and pay["description"] == "PAYROLL CO"
    future = schedule[(schedule["schedule_type"] == "expected_income")
                      & (schedule["scheduled_date"] > tx["transaction_date"].max())]
    assert (future["scheduled_date"].diff().dropna() == pd.Timedelta(days=14)).all()
    assert pd.Timestamp(pay["next_expected_date"]) == pd.Timestamp(pay["last_date"]) + pd.Timedelta(days=14)
    rent = next(i for i in summary if i["schedule_type"] == "upcoming_bill")
    assert rent["cadence"] == "monthly" and rent["next_expected_date"].endswith("-01")
    assert not any("CAFE" in i["description"] for i in summary)   # variable spending stays out


def test_pay_on_15th_and_month_end_is_monthly_not_biweekly():
    rows = []
    for d in pd.date_range("2026-01-01", "2026-08-31", freq="D"):
        if d.day == 15 or d.is_month_end:
            rows.append((d, "PAYROLL", 2000.0))
        rows.append((d, "CAFE", -20.0))
    df = pd.DataFrame(rows, columns=["date", "description", "amount"])
    df["balance"] = 1000 + df["amount"].cumsum()
    tx, _ = standardize_transactions(df)
    schedule, summary = detect_schedule(tx)
    assert sorted((i["cadence"], i["typical_day_of_month"]) for i in summary) == [
        ("monthly", 15), ("monthly", 31)]
    future = schedule[schedule["scheduled_date"] > tx["transaction_date"].max()]
    assert future["scheduled_date"].dt.strftime("%m-%d").tolist() == ["09-15", "09-30"]


def test_semi_monthly_training_pay_becomes_two_monthly_slots():
    raw = pd.read_csv(RAW, dtype=str)
    tx, _ = standardize_transactions(raw[raw["user_id"] == "U001"])
    _, summary = detect_schedule(tx)
    pay_days = sorted(i["typical_day_of_month"] for i in summary
                      if i["schedule_type"] == "expected_income")
    assert pay_days == [15, 28]


# ---------------------------------------------------------------- pipeline + backtest
def test_backtest_never_sees_the_hidden_days(stages):
    tx, _ = standardize_transactions(_bank_rows(days=200))
    options = UploadOptions(forecast_days=30)
    first = backtest(tx, options, stages)
    cutoff = pd.Timestamp(first["cutoff_date"])
    changed = tx.copy()
    after = changed["transaction_date"] > cutoff
    changed.loc[after & (changed["transaction_type"] == "expense"), "amount"] *= 5
    second = backtest(changed, options, stages)
    predicted = [d["predicted_net_cashflow"] for d in first["daily"]]
    assert predicted == [d["predicted_net_cashflow"] for d in second["daily"]]
    assert first["daily_net_cashflow"] != second["daily_net_cashflow"]   # actuals did change


def test_short_history_is_rejected(stages):
    with pytest.raises(InsufficientHistoryError):
        run_upload(_csv(_bank_rows(days=60)), UploadOptions(), stages)


def test_backtest_is_skipped_with_a_reason_when_history_is_short(stages):
    result = run_upload(_csv(_bank_rows(days=130)), UploadOptions(), stages)
    assert result.forecast.daily.shape[0] == 30
    assert result.backtest["ran"] is False and "150" in result.backtest["reason"]


# ---------------------------------------------------------------- API
def test_api_forecasts_the_example_new_user(client):
    with open(EXAMPLE, "rb") as fh:
        r = client.post("/api/v1/upload/forecast",
                        files={"file": ("new_user_bank_export.csv", fh, "text/csv")},
                        data={"minimum_reserve": "1500"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["forecast"]["model"]["name"] == "RandomForestRegressor"
    assert body["forecast"]["forecast_horizon_days"] == 30
    assert body["profile_used"]["minimum_reserve"] == 1500
    assert body["risk"]["required_reserve"] == 1500
    assert body["backtest"]["ran"] is True and len(body["backtest"]["daily"]) == 30
    cadences = {i["cadence"] for i in body["schedule_detected"]}
    assert cadences == {"biweekly", "monthly"}


def test_api_accepts_the_training_format(client):
    raw = pd.read_csv(RAW)
    data = _csv(raw[raw["user_id"] == "U003"])
    r = client.post("/api/v1/upload/forecast", files={"file": ("u003.csv", io.BytesIO(data))},
                    data={"forecast_days": "14", "backtest": "false"})
    assert r.status_code == 200, r.text
    assert r.json()["forecast"]["forecast_horizon_days"] == 14
    assert r.json()["backtest"] is None


@pytest.mark.parametrize("csv, data, status", [
    (b"foo,bar\n1,2\n", {}, 422),                                   # no date column
    (b"date,description,amount\n2026-01-01,x,-5\n", {}, 422),       # no balance information
    (None, {"forecast_days": "0"}, 400),                             # horizon out of range
])
def test_api_errors(client, csv, data, status):
    content = csv if csv is not None else _csv(_bank_rows(days=200))
    r = client.post("/api/v1/upload/forecast", files={"file": ("f.csv", io.BytesIO(content))},
                    data=data)
    assert r.status_code == status, r.text
    assert "error" in r.json()
