"""Forecast a new user from a transactions CSV with the trained model (no API server needed).

    python scripts/forecast_from_csv.py data/sample/new_user_bank_export.csv
    python scripts/forecast_from_csv.py my_bank.csv --current-balance 2450.10 --minimum-reserve 500

Format guide: docs/upload_format.md
"""
import argparse
import json
from pathlib import Path

from flow_cast.pipeline.stage_pipeline import StagePipeline
from flow_cast.pipeline.upload_pipeline import UploadOptions, run_upload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--forecast-days", type=int, default=30)
    parser.add_argument("--current-balance", type=float)
    parser.add_argument("--minimum-reserve", type=float)
    parser.add_argument("--monthly-income", type=float)
    parser.add_argument("--monthly-rent", type=float)
    parser.add_argument("--user-id")
    parser.add_argument("--no-backtest", action="store_true")
    parser.add_argument("--daily", action="store_true", help="also print the day-by-day tables")
    args = parser.parse_args()

    options = UploadOptions(user_id=args.user_id, current_balance=args.current_balance,
                            minimum_reserve=args.minimum_reserve, monthly_income=args.monthly_income,
                            monthly_rent=args.monthly_rent, forecast_days=args.forecast_days,
                            backtest=not args.no_backtest)
    r = run_upload(args.csv.read_bytes(), options, StagePipeline(), filename=args.csv.name)
    backtest = dict(r.backtest)
    if not args.daily:
        backtest.pop("daily", None)
    out = {
        "upload": r.report.__dict__,
        "profile_used": r.profile_used,
        "assumptions": r.assumptions,
        "schedule_detected": r.schedule_detected,
        "model": r.forecast.model_used,
        "forecast_summary": r.forecast.summary,
        "risk": {"status": r.context.risk.status, "score": r.context.risk.score,
                 "explanation": r.context.risk.explanation},
        "key_insights": r.context.insights.insights[:5],
        "backtest": backtest,
    }
    if args.daily:
        daily = r.forecast.daily.assign(date=r.forecast.daily["date"].dt.strftime("%Y-%m-%d"))
        out["daily_forecast"] = daily.to_dict("records")
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
