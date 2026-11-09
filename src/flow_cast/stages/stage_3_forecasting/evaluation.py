"""Forecast metrics. All models and baselines are scored on the same rows and the same total-net target."""
import numpy as np
import pandas as pd


def directional_accuracy(actual: pd.Series, predicted: pd.Series) -> float:
    """Share of days where sign(predicted) == sign(actual), over days with non-zero actual."""
    mask = actual != 0
    return float((np.sign(actual[mask]) == np.sign(predicted[mask])).mean()) if mask.any() else float("nan")


def evaluate_forecast(frame: pd.DataFrame, actual_col: str, pred_col: str) -> dict:
    """`frame` needs user_id, date, actual_col, pred_col (total net cashflow)."""
    err = frame[actual_col] - frame[pred_col]
    per_user_total_err = frame.groupby("user_id").apply(
        lambda g: abs(g[actual_col].sum() - g[pred_col].sum()), include_groups=False
    )
    return {
        "mae": float(err.abs().mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "directional_accuracy": directional_accuracy(frame[actual_col], frame[pred_col]),
        "window_net_mae": float(per_user_total_err.mean()),   # error of the whole-window cumulative net
        "n_rows": int(len(frame)),
    }
