"""Risk status thresholds and the negative-balance override, read from configs/risk_config.yaml.

Boundary convention (from the config): thresholds are inclusive lower bounds, checked from the
highest down, so score >= CRITICAL threshold -> CRITICAL, a score exactly on a threshold takes
the higher status, and LOW starts at 0.
"""
from flow_cast.common.constants import RISK_STATUSES
from flow_cast.stages.stage_4_risk.config import load_risk_config


def status_for_score(score: float, config: dict | None = None) -> str:
    thresholds = load_risk_config(config)["status_thresholds"]
    for status in reversed(RISK_STATUSES):                       # CRITICAL -> LOW
        if score >= thresholds[status]:
            return status
    return RISK_STATUSES[0]


def at_least(status: str, floor: str) -> str:
    """The more severe of two statuses."""
    return max(status, floor, key=RISK_STATUSES.index)


def classify(score: float, negative_balance: bool, config: dict | None = None) -> tuple[str, str, bool]:
    """Return (final status, status from the score alone, override applied).

    Mandatory rule: if any projected balance is negative and `critical_if_balance_negative` is
    set, the status is at least CRITICAL, whatever the score and however the path ends.
    """
    cfg = load_risk_config(config)
    score_status = status_for_score(score, cfg)
    status = score_status
    if cfg["critical_if_balance_negative"] and negative_balance:
        status = at_least(score_status, "CRITICAL")
    return status, score_status, status != score_status
