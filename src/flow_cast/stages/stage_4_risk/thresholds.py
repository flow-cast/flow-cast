"""Risk status thresholds, read from configs/risk_config.yaml."""
from flow_cast.common.paths import load_config


def status_for_score(score: float, config: dict | None = None) -> str:
    thresholds = (config or load_config("risk_config"))["status_thresholds"]
    for status, minimum in sorted(thresholds.items(), key=lambda kv: kv[1], reverse=True):
        if score >= minimum:
            return status
    return min(thresholds, key=thresholds.get)
