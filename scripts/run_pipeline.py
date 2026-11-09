"""Run Categorization -> Insights -> Forecast -> Risk for one user and print the result."""
import argparse
import json

from flow_cast.pipeline.inference_pipeline import InferencePipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", default="U001")
    args = parser.parse_args()
    ctx = InferencePipeline().run(args.user_id)
    print(json.dumps({
        "user_id": ctx.user_id,
        "current_balance": ctx.current_balance,
        "spending_summary": ctx.categorized.summary,
        "insights": ctx.insights.insights,
        "forecast": ctx.forecast.summary,
        "model_used": ctx.forecast.model_used,
        "risk": {"status": ctx.risk.status, "score": ctx.risk.score,
                 "reserve_breached": ctx.risk.reserve_breached, "explanation": ctx.risk.explanation,
                 "recommendations": ctx.risk.recommendations},
    }, indent=2))


if __name__ == "__main__":
    main()
