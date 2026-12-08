"""Validate and prepare the Stage 3 forecast before any risk is computed.

Policy (errors vs. preprocessing):
- Errors (DataValidationError): no forecast, empty forecast, missing `date` / `projected_balance`
  columns, unparseable dates, missing / non-numeric / NaN / infinite balances, duplicate dates,
  gaps or non-daily intervals, and a horizon that disagrees with the forecast summary. A missing
  balance is never filled (filling with 0 would invent a negative-balance risk).
- Preprocessing (reported as a warning): rows out of date order are sorted.
"""
import numpy as np
import pandas as pd

from flow_cast.common.exceptions import DataValidationError

REQUIRED_COLUMNS = ("date", "projected_balance")
# Optional Stage 3 columns used only for explanations; validated when present.
OPTIONAL_NUMERIC = ("scheduled_inflow", "scheduled_outflow", "forecasted_net_cashflow")


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    bad = values.isna() | ~np.isfinite(values.astype(float))
    if bad.any():
        raise DataValidationError(
            f"Forecast column '{column}' has {int(bad.sum())} missing, non-numeric or infinite values")
    return values.astype(float)


def prepare_forecast(daily: pd.DataFrame | None, summary: dict | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Return (validated forecast sorted by date, warnings). Never mutates the input."""
    if daily is None:
        raise DataValidationError("No forecast was provided to the risk assessment")
    if not isinstance(daily, pd.DataFrame) or daily.empty:
        raise DataValidationError("The forecast is empty; risk cannot be assessed")
    missing = [c for c in REQUIRED_COLUMNS if c not in daily.columns]
    if missing:
        raise DataValidationError(f"Forecast is missing required columns {missing}")

    warnings: list[str] = []
    out = daily.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if out["date"].isna().any():
        raise DataValidationError("Forecast has missing or unparseable dates")
    out["date"] = out["date"].dt.normalize()
    if out["date"].duplicated().any():
        dupes = sorted(out.loc[out["date"].duplicated(), "date"].dt.strftime("%Y-%m-%d").unique())
        raise DataValidationError(f"Forecast has duplicate dates: {dupes}")
    if not out["date"].is_monotonic_increasing:
        out = out.sort_values("date")
        warnings.append("Forecast rows were not in date order and were sorted.")
    out = out.reset_index(drop=True)

    steps = out["date"].diff().dropna()
    if (steps != pd.Timedelta(days=1)).any():
        raise DataValidationError("Forecast dates must be consecutive days with no gaps")

    out["projected_balance"] = _numeric(out, "projected_balance")
    for column in OPTIONAL_NUMERIC:
        if column in out.columns:
            out[column] = _numeric(out, column)

    if summary and "horizon_days" in summary and int(summary["horizon_days"]) != len(out):
        raise DataValidationError(
            f"Forecast summary says {summary['horizon_days']} days but the forecast has {len(out)}")
    return out, warnings
