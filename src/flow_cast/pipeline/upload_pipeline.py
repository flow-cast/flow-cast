"""Forecast a NEW user from an uploaded transactions CSV with the already-trained model.

upload -> standardize (data/upload_adapter.py) -> derive schedule + profile -> Stages 1-4,
plus an optional holdout backtest: the last `forecast_days` days are hidden, forecast from
the earlier data only, and compared with what really happened. The model is never retrained.
"""
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from flow_cast.common.exceptions import DataValidationError
from flow_cast.common.paths import load_config
from flow_cast.data.cleaner import clean_schedule
from flow_cast.data.schemas import SCHEDULE_BILL, SCHEDULE_INCOME
from flow_cast.data.upload_adapter import UploadReport, read_csv_bytes, standardize_transactions
from flow_cast.pipeline.inference_pipeline import InferencePipeline
from flow_cast.pipeline.stage_pipeline import StagePipeline
from flow_cast.pipeline.workflow_context import WorkflowContext
from flow_cast.preprocessing.pipeline import preprocess_datasets
from flow_cast.stages.stage_3_forecasting.historical_cashflow import build_historical_cashflow
from flow_cast.stages.stage_3_forecasting.scheduled_cashflow import project_schedule
from flow_cast.stages.stage_3_forecasting.schemas import ForecastResult

DAYS_PER_MONTH = 365.25 / 12


@dataclass
class UploadOptions:
    user_id: str | None = None
    current_balance: float | None = None   # today's checking balance, if the file has no balances
    minimum_reserve: float | None = None
    monthly_income: float | None = None    # overrides the value derived from the file
    monthly_rent: float | None = None
    forecast_days: int = 30
    backtest: bool = True


@dataclass
class UploadResult:
    report: UploadReport
    profile_used: dict
    schedule_detected: list[dict]
    assumptions: list[str]
    context: WorkflowContext                # Stages 1-4 for the uploaded user
    forecast: ForecastResult
    model_metadata: dict
    backtest: dict = field(default_factory=dict)


# ---------------------------------------------------------------- schedule and profile
def _merchant_key(text: str) -> str:
    """'PAYROLL ACME 12/15 #4411' and 'PAYROLL ACME 01/15 #4519' -> 'payroll acme'."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]+", " ", str(text).lower())).strip()


def _is_housing(tx: pd.DataFrame, keywords: list[str]) -> pd.Series:
    text = (tx["merchant"].astype(str) + " " + tx["description"].astype(str)).str.lower()
    pattern = "|".join(rf"\b{re.escape(k)}\b" for k in keywords)
    return tx["category"].str.lower().eq("housing") | text.str.contains(pattern, regex=True)


def _display_name(descriptions: pd.Series) -> str:
    """Most common description with reference numbers removed."""
    names = descriptions.astype(str).str.replace(r"[#\d]+", " ", regex=True)
    return re.sub(r"\s+", " ", names.mode().iloc[0]).strip() or "Recurring item"


def _fixed_cadence(dates: pd.Series, cfg: dict) -> int | None:
    """7 or 14 when payments arrive on a fixed weekly/biweekly cycle, else None."""
    gaps = dates.diff().dt.days.dropna()
    if len(gaps) < cfg["min_months"] * 2 - 1:
        return None
    for step in (7, 14):
        if abs(gaps.median() - step) <= 1 and gaps.std(ddof=0) <= cfg["max_cycle_gap_std"]:
            return step
    return None


def _monthly_slots(g: pd.DataFrame, end: pd.Timestamp, cfg: dict) -> list[tuple[int, pd.DataFrame]]:
    """Payments on fixed days of the month (one slot each, e.g. the 15th and the 28th)."""
    month = g["transaction_date"].dt.to_period("M")
    slot = g.groupby(month).cumcount() + 1
    accepted = []
    for s, items in g.groupby(slot):
        months = items["transaction_date"].dt.to_period("M")
        span = (months.max() - months.min()).n + 1
        mean = items["amount"].mean()
        amount_cv = items["amount"].std(ddof=0) / mean if mean > 0 else np.inf
        if (months.nunique() >= cfg["min_months"]
                and months.nunique() / span >= cfg["min_month_coverage"]
                and items["transaction_date"].dt.day.std(ddof=0) <= cfg["max_day_std"]
                and amount_cv <= cfg["max_amount_cv"]
                and (end - items["transaction_date"].max()).days <= cfg["active_within_days"]):
            accepted.append((s, items))
    return accepted


def detect_schedule(transactions: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Recurring income and housing payments, as a schedule in the training format.

    Like the training schedule, it holds only income and rent-type bills; every other
    expense stays in the variable part the model predicts. Items are listed at their real
    past dates and amounts and extended `horizon_days` past the end of the data, using only
    data up to that end: weekly/biweekly items every 7/14 days, monthly items on their usual
    day (project_schedule). Pay on several fixed days a month becomes one item per slot
    ("#1", "#2"). Returns (schedule, summary).
    """
    cfg = load_config("data_config")["upload"]["schedule"]
    tx = transactions
    end = tx["transaction_date"].max()
    through = end + pd.Timedelta(days=load_config("model_config")["forecast"]["horizon_days"])
    kind = pd.Series(None, index=tx.index, dtype=object)
    kind[tx["transaction_type"] == "income"] = SCHEDULE_INCOME
    kind[(tx["transaction_type"] == "expense") & _is_housing(tx, cfg["housing_keywords"])] = SCHEDULE_BILL
    cands = tx[kind.notna()].assign(kind=kind[kind.notna()])
    user, account = tx["user_id"].iloc[0], tx["account_id"].iloc[0]

    rows, summary = [], []

    def add(sched_type, label, cadence, items, future_dates=()):
        for r in items.itertuples():
            rows.append((sched_type, label, r.transaction_date, float(r.amount), cadence))
        for d in future_dates:
            rows.append((sched_type, label, d, float(items["amount"].iloc[-1]), cadence))
        summary.append({
            "description": label, "schedule_type": sched_type, "cadence": cadence,
            "occurrences": len(items),
            "typical_day_of_month": int(items["transaction_date"].dt.day.mode().iloc[0]),
            "typical_amount": round(float(items["amount"].median()), 2),
            "last_amount": round(float(items["amount"].iloc[-1]), 2),
            "last_date": str(items["transaction_date"].max().date()),
        })

    for (sched_type, _), g in cands.groupby(["kind", cands["merchant"].map(_merchant_key)]):
        g = g.sort_values("transaction_date")
        name = _display_name(g["merchant"])
        mean = g["amount"].mean()
        stable = mean > 0 and g["amount"].std(ddof=0) / mean <= cfg["max_amount_cv"]
        active = (end - g["transaction_date"].max()).days <= cfg["active_within_days"]
        # Fixed days of the month first (e.g. 15th + month end: gaps of 13-17 days, which
        # must not be read as biweekly); only otherwise a fixed 7/14-day cycle.
        slots = _monthly_slots(g, end, cfg)
        if sum(len(items) for _, items in slots) < 0.9 * len(g):
            step = _fixed_cadence(g["transaction_date"], cfg) if stable and active else None
            if step:
                last = g["transaction_date"].max()
                future = pd.date_range(last + pd.Timedelta(days=step), through, freq=f"{step}D")
                add(sched_type, name, "weekly" if step == 7 else "biweekly", g, future)
                continue
        for s, items in slots:
            add(sched_type, f"{name} #{s}" if len(slots) > 1 else name, "monthly", items)

    columns = ["schedule_id", "user_id", "account_id", "schedule_type", "description",
               "scheduled_date", "expected_amount", "currency", "is_active"]
    if not rows:
        empty = pd.DataFrame(columns=columns).astype({"scheduled_date": "datetime64[ns]",
                                                      "expected_amount": float})
        return empty, []
    out = pd.DataFrame(rows, columns=["schedule_type", "description", "scheduled_date",
                                      "expected_amount", "cadence"]).assign(user_id=user)
    monthly = out[out["cadence"] == "monthly"]
    if not monthly.empty:   # pre-extend monthly items too, so every item ends near `through`
        out = pd.concat([out[out["cadence"] != "monthly"], project_schedule(monthly, through)],
                        ignore_index=True)
    out = out.assign(user_id=user, account_id=account, currency="USD", is_active=True)
    out = out.sort_values("scheduled_date").reset_index(drop=True)
    out["schedule_id"] = [f"US{i:06d}" for i in range(1, len(out) + 1)]
    for item in summary:
        future = out.loc[(out["description"] == item["description"])
                         & (out["schedule_type"] == item["schedule_type"])
                         & (out["scheduled_date"] > end), "scheduled_date"]
        item["next_expected_date"] = str(future.min().date()) if not future.empty else None
    summary.sort(key=lambda i: (i["schedule_type"], -i["typical_amount"]))
    return out[columns], summary


def derive_profile(transactions: pd.DataFrame, options: UploadOptions,
                   assumptions: list[str]) -> pd.DataFrame:
    """One user_profiles row. monthly_income / monthly_rent are model features."""
    cfg = load_config("data_config")["upload"]["schedule"]
    tx = transactions
    first, last = tx["transaction_date"].min(), tx["transaction_date"].max()
    months = max(((last - first).days + 1) / DAYS_PER_MONTH, 1.0)

    def monthly(mask: pd.Series) -> float:
        return round(float(tx.loc[mask, "amount"].sum()) / months, 2)

    income = options.monthly_income
    if income is None:
        income = monthly(tx["transaction_type"] == "income")
        assumptions.append(f"monthly_income {income:,.2f} = average income per month in the file")
    rent = options.monthly_rent
    if rent is None:
        rent = monthly((tx["transaction_type"] == "expense") & _is_housing(tx, cfg["housing_keywords"]))
        assumptions.append(f"monthly_rent {rent:,.2f} = average housing payments per month in the file")
    reserve = options.minimum_reserve
    if reserve is None:
        reserve = load_config("risk_config")["default_minimum_reserve"]
        assumptions.append(f"minimum_reserve not given; the default {reserve:,.2f} was used")

    first_row = tx.iloc[0]
    sign = 1.0 if first_row["transaction_type"] in ("income", "refund", "transfer_in") else -1.0
    return pd.DataFrame([{
        "user_id": first_row["user_id"],
        "checking_account_id": first_row["account_id"],
        "opening_checking_balance": float(first_row["balance_after_transaction"])
        - sign * float(first_row["amount"]),
        "monthly_income": float(income), "monthly_rent": float(rent),
        "minimum_reserve": float(reserve), "currency": "USD",
    }])


def build_pipeline(transactions: pd.DataFrame, options: UploadOptions, stages: StagePipeline,
                   assumptions: list[str], end_date=None,
                   ) -> tuple[InferencePipeline, pd.DataFrame, list[dict]]:
    """Cleaned datasets for one uploaded user -> a pipeline that reuses the loaded model."""
    profile = derive_profile(transactions, options, assumptions)
    data = preprocess_datasets({"transactions": transactions, "user_profiles": profile})
    schedule, summary = detect_schedule(data["transactions"])
    data["schedule"] = clean_schedule(schedule) if not schedule.empty else schedule
    pipeline = InferencePipeline.from_cleaned(data, stages)
    if end_date is not None:   # backtest: the history ends at the cutoff, not the last transaction
        pipeline.daily = build_historical_cashflow(data["transactions"], end_date=end_date)
    return pipeline, data["schedule"], summary


# ---------------------------------------------------------------- backtest
def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    err = predicted - actual
    return {"mae": round(float(np.abs(err).mean()), 2),
            "rmse": round(float(np.sqrt((err ** 2).mean())), 2),
            "total_error": round(float(err.sum()), 2)}


def backtest(transactions: pd.DataFrame, options: UploadOptions, stages: StagePipeline) -> dict:
    """Hide the last `forecast_days` days, forecast them from the rest, compare with reality."""
    horizon = options.forecast_days
    min_days = load_config("model_config")["forecast"]["min_history_days"]
    end = transactions["transaction_date"].max()
    cutoff = end - pd.Timedelta(days=horizon)
    past = transactions[transactions["transaction_date"] <= cutoff]
    available = (cutoff - transactions["transaction_date"].min()).days + 1
    if past.empty or available < min_days:
        return {"ran": False, "reason": f"needs {min_days + horizon} days of history "
                f"({min_days} to forecast from + {horizon} to check); the file has "
                f"{(end - transactions['transaction_date'].min()).days + 1}"}

    notes: list[str] = []
    pipeline, _, _ = build_pipeline(past, options, stages, notes, end_date=cutoff)
    user_id = past["user_id"].iloc[0]
    start_balance = pipeline.current_balance(user_id)
    fc = pipeline.run_forecast(user_id, horizon).daily

    actual = (build_historical_cashflow(transactions, end_date=end)
              .set_index("date").reindex(fc["date"])["net_cashflow"].fillna(0.0).to_numpy())
    predicted = fc["forecasted_net_cashflow"].to_numpy()
    schedule_only = (fc["scheduled_inflow"] - fc["scheduled_outflow"]).to_numpy()
    recent = pipeline.daily[pipeline.daily["date"] > cutoff - pd.Timedelta(days=30)]
    moving_avg = np.full(horizon, float(recent["net_cashflow"].mean()))

    model_m = _metrics(actual, predicted)
    baselines = {"schedule_only": _metrics(actual, schedule_only),
                 "average_last_30_days": _metrics(actual, moving_avg)}
    ref = baselines["schedule_only"]["mae"]
    relative = max(0.0, 100 * (1 - model_m["mae"] / ref)) if ref > 0 else None

    actual_path = start_balance + np.cumsum(actual)    # transfers excluded, like the forecast
    predicted_path = fc["projected_balance"].to_numpy()
    daily = [{"date": d.strftime("%Y-%m-%d"),
              "predicted_net_cashflow": round(float(p), 2), "actual_net_cashflow": round(float(a), 2),
              "predicted_balance": round(float(pb), 2), "actual_balance": round(float(ab), 2)}
             for d, p, a, pb, ab in zip(fc["date"], predicted, actual, predicted_path, actual_path)]
    return {
        "ran": True,
        "description": (f"Forecast made as if today were {cutoff.date()} using only earlier data, "
                        f"then compared with the real {horizon} days that followed. The model "
                        "was not retrained and never saw this file."),
        "cutoff_date": str(cutoff.date()), "horizon_days": horizon,
        "start_balance": round(start_balance, 2),
        "daily_net_cashflow": {"model": model_m, **baselines},
        "beats_schedule_only": model_m["mae"] < baselines["schedule_only"]["mae"],
        "beats_average_last_30_days": model_m["mae"] < baselines["average_last_30_days"]["mae"],
        "relative_score_vs_schedule_only": None if relative is None else round(relative, 1),
        "relative_score_definition": "max(0, 100 * (1 - model MAE / schedule-only MAE)); "
                                     "not an accuracy percentage",
        "balance": {
            "predicted_ending": round(float(predicted_path[-1]), 2),
            "actual_ending": round(float(actual_path[-1]), 2),
            "ending_error": round(float(predicted_path[-1] - actual_path[-1]), 2),
            "predicted_minimum": round(float(predicted_path.min()), 2),
            "actual_minimum": round(float(actual_path.min()), 2),
            "mae": round(float(np.abs(predicted_path - actual_path).mean()), 2),
            "note": "actual balance = start balance + real net cashflow; transfers between "
                    "the user's own accounts are excluded, as in the forecast",
        },
        "daily": daily,
    }


# ---------------------------------------------------------------- entry point
def run_upload(content: bytes, options: UploadOptions, stages: StagePipeline,
               filename: str | None = None) -> UploadResult:
    """Uploaded CSV bytes -> Stages 1-4 for that user (+ backtest). The trained model is required."""
    horizon_max = load_config("model_config")["forecast"]["horizon_days"]
    if not 1 <= options.forecast_days <= horizon_max:
        raise DataValidationError(f"forecast_days must be between 1 and {horizon_max}")
    stages.stage3.require_model()   # this is a test of the trained model: never a silent baseline

    raw = read_csv_bytes(content, filename)
    transactions, report = standardize_transactions(
        raw, user_id=options.user_id, current_balance=options.current_balance, filename=filename)
    assumptions: list[str] = []
    pipeline, schedule, schedule_summary = build_pipeline(transactions, options, stages, assumptions)
    if schedule.empty:
        report.warnings.append("No recurring income or rent was found, so the model predicts "
                               "all cashflow (nothing is treated as scheduled)")
    user_id = report.user_id
    ctx = pipeline.run(user_id, horizon=options.forecast_days)

    profile = pipeline.profile(user_id)
    result = UploadResult(
        report=report,
        profile_used={k: round(float(profile[k]), 2)
                      for k in ("monthly_income", "monthly_rent", "minimum_reserve")}
        | {"current_balance": round(ctx.current_balance, 2)},
        schedule_detected=schedule_summary,
        assumptions=assumptions,
        context=ctx, forecast=ctx.forecast, model_metadata=stages.stage3.metadata,
    )
    if options.backtest:
        result.backtest = backtest(transactions, options, stages)
    return result
