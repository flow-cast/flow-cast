"""Evaluate and validate Stage 2 (Insights) across all users.

Usage:  python scripts/evaluate_insights.py
Writes: reports/model_evaluation/insights_evaluation.json
"""
import json
from dataclasses import asdict

from flow_cast.common.paths import project_path
from flow_cast.common.utils import save_json
from flow_cast.pipeline.inference_pipeline import InferencePipeline
from flow_cast.stages.stage_2_insights.evaluation import (
    evaluate_detectors,
    output_is_json_safe,
    reserve_source_agreement,
)


def validate_all_users(pipeline: InferencePipeline) -> dict:
    """Run Stages 1-2 for every user and check the output is sane."""
    problems, counts, types = [], {}, {}
    for user_id in pipeline.user_ids():
        res = pipeline.run(user_id).insights
        counts[user_id] = len(res.cards)
        for card in res.cards:
            types[card.type] = types.get(card.type, 0) + 1
            if not output_is_json_safe(asdict(card)):
                problems.append(f"{user_id}: NaN/Infinity in {card.type} evidence")
        if not res.insights:
            problems.append(f"{user_id}: no insights")
        if res.reserve_pressure is None:
            problems.append(f"{user_id}: no reserve-pressure result")
    return {
        "users": len(counts), "min_cards": min(counts.values()), "max_cards": max(counts.values()),
        "cards_by_type": types, "problems": problems,
    }


def main() -> None:
    pipeline = InferencePipeline()
    service = pipeline.stages.stage2
    histories = {u: service.user_history(pipeline.data["transactions"], u) for u in pipeline.user_ids()}

    report = {
        "detectors": evaluate_detectors(histories),
        "reserve_source_agreement": reserve_source_agreement(
            histories, pipeline.data["daily_forecasting"], pipeline.data["transactions"]),
        "validation": validate_all_users(pipeline),
    }
    path = project_path("reports/model_evaluation/insights_evaluation.json")
    save_json(report, path)

    d = report["detectors"]
    for name in ("recurring", "anomaly"):
        m = d[name]
        print(f"{name:<10} accuracy={m['accuracy']:.3f} precision={m['precision']:.3f} "
              f"recall={m['recall']:.3f} f1={m['f1']:.3f} confusion={m['confusion_matrix']}")
    print("anomaly threshold sweep:", json.dumps(
        {t: (m["precision"], m["recall"]) for t, m in d["anomaly_threshold_sweep"].items()}))
    print("reserve source agreement:", report["reserve_source_agreement"])
    print("validation:", json.dumps(report["validation"], indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
