"""Regression metrics. Every approach is scored on the same rows and the same target.

Because actual and forecast net share the same scheduled component, MAE and RMSE on
total net cashflow are identical to MAE and RMSE on the variable target.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


def evaluate_predictions(test: pd.DataFrame, actual: pd.Series, predicted: pd.Series) -> dict:
    """`test` supplies user_id; `actual` / `predicted` are aligned variable net cashflow."""
    if predicted.isna().any():
        raise ValueError("predictions contain NaN; approaches must be scored on identical rows")
    err = actual - predicted
    per_user_window = err.groupby(test["user_id"]).sum().abs()
    return {
        "mae": float(err.abs().mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "r2": float(r2_score(actual, predicted)),
        "median_ae": float(err.abs().median()),
        "mean_error": float(err.mean()),   # actual - predicted; > 0 means under-forecasting cash
        "window_net_mae": float(per_user_window.mean()),   # error of cumulative net per user
        "n_rows": len(err),
    }


def relative_score(mae: float, reference_mae: float) -> float:
    """max(0, 100 * (1 - MAE / MAE_reference)). A relative error reduction, not an accuracy."""
    return float(max(0.0, 100.0 * (1.0 - mae / reference_mae)))


def improvement_pct(baseline_mae: float, model_mae: float) -> float:
    """100 * (MAE_baseline - MAE_model) / MAE_baseline."""
    return float(100.0 * (baseline_mae - model_mae) / baseline_mae)


def comparison_table(metrics: dict[str, dict]) -> pd.DataFrame:
    """One consolidated table, best MAE first."""
    return pd.DataFrame(metrics).T.sort_values("mae")
