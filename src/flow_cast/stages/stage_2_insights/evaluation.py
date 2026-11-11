"""Evaluate the Stage 2 detectors against the synthetic ground-truth flags, for all users.

`is_recurring` and `is_anomaly` are used ONLY here, as labels to score predictions.
The detectors never see them. Note that thresholds were tuned on this same data, so
these numbers are optimistic; treat them as a sanity check, not a real-world estimate.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from flow_cast.common.constants import EXPENSE
from flow_cast.common.paths import load_config
from flow_cast.stages.stage_2_insights.anomaly_detection import score_expenses
from flow_cast.stages.stage_2_insights.recurring_payments import detect_recurring, recurring_mask
from flow_cast.stages.stage_2_insights.reserve_pressure import daily_closing_balance


def classification_metrics(y_true, y_pred) -> dict:
    """Accuracy, precision, recall, F1 and the 2x2 confusion matrix [[TN, FP], [FN, TP]]."""
    y_true, y_pred = np.asarray(y_true, dtype=bool), np.asarray(y_pred, dtype=bool)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[False, True]).tolist(),
        "positives": int(y_true.sum()),
        "rows": len(y_true),
    }


def score_all_users(histories: dict[str, pd.DataFrame], config: dict | None = None) -> pd.DataFrame:
    """One row per expense (all users) with labels, recurring prediction and anomaly z-score."""
    cfg = config or load_config("insights_config")
    frames = []
    for user_id, hist in histories.items():
        exp = hist[hist["flow_class"] == EXPENSE]
        recurring = detect_recurring(hist, cfg)
        scored = score_expenses(hist, recurring)
        frames.append(pd.DataFrame({
            "user_id": user_id,
            "category": exp["category"],
            "is_recurring": exp["is_recurring"].astype(bool),
            "is_anomaly": exp["is_anomaly"].astype(bool),
            "pred_recurring": recurring_mask(exp, recurring),
            # Recurring rows have no score: they are never flagged as anomalies.
            "robust_z": scored["robust_z"].reindex(exp.index),
            "category_n": scored["n"].reindex(exp.index),
        }))
    return pd.concat(frames, ignore_index=True)


def anomaly_predictions(scored: pd.DataFrame, threshold: float, min_n: int) -> pd.Series:
    return (scored["robust_z"] > threshold) & (scored["category_n"] >= min_n)


def evaluate_detectors(histories: dict[str, pd.DataFrame], config: dict | None = None,
                       thresholds=(3.0, 3.5, 4.0, 5.0, 6.0)) -> dict:
    cfg = config or load_config("insights_config")
    scored = score_all_users(histories, cfg)
    min_n = cfg["anomaly"]["min_category_transactions"]
    pred = anomaly_predictions(scored, cfg["anomaly"]["zscore_threshold"], min_n)

    per_category = {
        cat: classification_metrics(g["is_anomaly"], pred[g.index])
        for cat, g in scored.groupby("category") if g["is_anomaly"].any()
    }
    sweep = {
        str(t): {k: v for k, v in classification_metrics(
            scored["is_anomaly"], anomaly_predictions(scored, t, min_n)).items() if k != "confusion_matrix"}
        for t in thresholds
    }
    return {
        "recurring": classification_metrics(scored["is_recurring"], scored["pred_recurring"]),
        "anomaly": classification_metrics(scored["is_anomaly"], pred),
        "anomaly_per_category": per_category,
        "anomaly_threshold_sweep": sweep,
        "anomaly_threshold": cfg["anomaly"]["zscore_threshold"],
    }


def reserve_source_agreement(histories: dict[str, pd.DataFrame], daily: pd.DataFrame,
                             transactions: pd.DataFrame) -> dict:
    """Compare our checking-account daily balance with `closing_balance` in the daily file.

    Finding: they agree except after transfers. On a transfer day the daily file takes
    the balance of the last row in file order, which is the SAVINGS leg (transfer_in),
    and carries it forward over following days with no transactions. Our balance uses
    checking rows only, in timestamp order, so it is the correct checking balance.
    """
    savings = transactions[~transactions["account_id"].str.endswith("CHK")]
    transfer_days = set(zip(savings["user_id"], savings["transaction_date"].dt.normalize()))
    days = mismatched = explained = 0
    for user_id, hist in histories.items():
        ours = daily_closing_balance(hist)
        theirs = daily[daily["user_id"] == user_id].set_index("date")["closing_balance"]
        joined = pd.concat([ours.rename("ours"), theirs.rename("theirs")], axis=1, join="inner")
        bad = (joined["ours"] - joined["theirs"]).abs() > 0.01
        # A mismatch is "explained" if it is on, or carried forward from, a transfer day.
        had_txn = set(hist["transaction_date"].dt.normalize())
        last_transfer_carry = False
        for day, is_bad in bad.items():
            if day in had_txn:
                last_transfer_carry = (user_id, day) in transfer_days
            days += 1
            if is_bad:
                mismatched += 1
                explained += last_transfer_carry
    return {"user_days": days, "matching": days - mismatched, "mismatched": mismatched,
            "mismatches_explained_by_transfers": explained}


def output_is_json_safe(obj) -> bool:
    """True if the object serialises to strict JSON (no NaN or Infinity)."""
    try:
        json.dumps(obj, allow_nan=False, default=str)
        return True
    except ValueError:
        return False
