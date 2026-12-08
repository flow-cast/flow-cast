"""Stage 4 orchestration.

Stage 3 forecast -> validate -> reserve -> breaches -> components -> score -> status
(+ negative-balance override) -> scheduled obligation -> explanation -> recommendations.

Stage 4 never re-forecasts: it reads `ForecastResult.daily` (one row per future day with
`projected_balance`) exactly as Stage 3 produced it.
"""
import pandas as pd

from flow_cast.common.exceptions import DataValidationError
from flow_cast.common.logging import get_logger
from flow_cast.stages.stage_3_forecasting.schemas import ForecastResult
from flow_cast.stages.stage_4_risk.breach_detection import detect_breaches
from flow_cast.stages.stage_4_risk.config import load_risk_config
from flow_cast.stages.stage_4_risk.explanations import explain
from flow_cast.stages.stage_4_risk.input_validation import prepare_forecast
from flow_cast.stages.stage_4_risk.obligations import bills_in_window, relevant_obligation
from flow_cast.stages.stage_4_risk.recommendations import recommend
from flow_cast.stages.stage_4_risk.reserve_checker import resolve_reserve
from flow_cast.stages.stage_4_risk.risk_scoring import (
    component_breakdown,
    compute_components,
    weighted_score,
)
from flow_cast.stages.stage_4_risk.schemas import RiskResult
from flow_cast.stages.stage_4_risk.thresholds import classify

logger = get_logger(__name__)


def _day(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


class RiskService:
    def __init__(self, config: dict | None = None):
        self.config = load_risk_config(config)

    def run(self, forecast: ForecastResult, profile_reserve: float | None,
            schedule: pd.DataFrame | None = None, user_id: str | None = None) -> RiskResult:
        """Assess one user's forecast.

        profile_reserve: `user_profiles.minimum_reserve` for this user.
        schedule: the cleaned income/bill schedule (any users; filtered to this user). Optional:
                  used only to name the scheduled bill behind a shortfall.
        user_id: the profile's user, checked against the forecast's user when given.
        """
        if forecast is None:
            raise DataValidationError("No forecast was provided to the risk assessment")
        if user_id is not None and user_id != forecast.user_id:
            raise DataValidationError(
                f"Forecast is for user '{forecast.user_id}' but the profile is for '{user_id}'")
        logger.info("Risk assessment started for %s", forecast.user_id)
        try:
            return self._assess(forecast, profile_reserve, schedule)
        except DataValidationError as exc:
            logger.warning("Risk assessment failed for %s: %s", forecast.user_id, exc)
            raise

    def _assess(self, forecast: ForecastResult, profile_reserve, schedule) -> RiskResult:
        cfg = self.config
        projected, warnings = prepare_forecast(forecast.daily, forecast.summary)
        reserve, reserve_source, reserve_warnings = resolve_reserve(profile_reserve, cfg)
        warnings += reserve_warnings
        horizon = len(projected)
        logger.info("Risk inputs validated for %s: %d forecast days", forecast.user_id, horizon)

        breach = detect_breaches(projected, reserve)
        if breach["breach_days"]:
            logger.info("Reserve breach for %s: %d days in %d periods", forecast.user_id,
                        breach["breach_days"], len(breach["periods"]))

        components = compute_components(projected, reserve, breach, cfg)
        # Status is read from the published (rounded) score so the two always agree.
        score = round(weighted_score(components, cfg), cfg["score_decimals"])
        status, score_status, overridden = classify(score, breach["negative_balance"], cfg)
        logger.info("Risk for %s: score %.1f -> %s%s", forecast.user_id, score, status,
                    " (negative-balance override)" if overridden else "")

        min_idx = projected["projected_balance"].idxmin()
        minimum = float(projected.loc[min_idx, "projected_balance"])
        min_date = _day(projected.loc[min_idx, "date"])
        start_date = _day(projected["date"].iloc[0])
        current = forecast.current_balance
        breach["below_at_start"] = (breach["first_breach_date"] == start_date and current is not None
                                    and not pd.isna(current) and current < reserve)
        # The bill that matters is the largest one paid before the first breach; when the user is
        # already below the reserve (or never breaches) it is the largest before the lowest point.
        reference = (breach["first_breach_date"]
                     if breach["breach_days"] and not breach["below_at_start"] else min_date)
        obligation = relevant_obligation(
            bills_in_window(projected, forecast.user_id, schedule), reference)

        return RiskResult(
            user_id=forecast.user_id, status=status, score=score, required_reserve=reserve,
            minimum_projected_balance=round(minimum, 2), minimum_balance_date=min_date,
            reserve_breached=breach["breach_days"] > 0, breach_days=breach["breach_days"],
            first_breach_date=breach["first_breach_date"],
            max_shortfall=round(breach["max_shortfall"], 2),
            explanation=explain(status, reserve, minimum, min_date, breach, horizon, score=score,
                                override_applied=overridden, obligation=obligation,
                                end_date=_day(projected["date"].iloc[-1]), current_balance=current),
            recommendations=recommend(projected, reserve, breach, status, obligation),
            forecast_horizon_days=horizon, score_status=score_status,
            negative_balance=breach["negative_balance"],
            first_negative_date=breach["first_negative_date"],
            negative_balance_override_applied=overridden,
            recovery_expected=breach["recovers_by_end"], recovery_date=breach["recovery_date"],
            breach_periods=breach["periods"], components=component_breakdown(components, cfg),
            upcoming_obligation=obligation, reserve_source=reserve_source, warnings=warnings,
        )
