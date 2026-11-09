"""Stage 4 orchestration: projected balance path -> reserve check -> breach -> score -> status."""
import pandas as pd

from flow_cast.common.paths import load_config
from flow_cast.stages.stage_3_forecasting.schemas import ForecastResult
from flow_cast.stages.stage_4_risk.breach_detection import detect_breaches
from flow_cast.stages.stage_4_risk.explanations import explain
from flow_cast.stages.stage_4_risk.recommendations import recommend
from flow_cast.stages.stage_4_risk.reserve_checker import check_reserve, required_reserve
from flow_cast.stages.stage_4_risk.risk_scoring import compute_risk_score
from flow_cast.stages.stage_4_risk.schemas import RiskResult
from flow_cast.stages.stage_4_risk.thresholds import status_for_score


class RiskService:
    def __init__(self):
        self.config = load_config("risk_config")

    def run(self, forecast: ForecastResult, profile_reserve: float | None) -> RiskResult:
        projected: pd.DataFrame = forecast.daily
        reserve = required_reserve(profile_reserve, self.config)
        reserve_check = check_reserve(projected["projected_balance"], reserve)
        breach = detect_breaches(projected, reserve)
        score = compute_risk_score(projected, reserve, breach, self.config)
        status = status_for_score(score, self.config)
        min_date = forecast.summary["minimum_balance_date"]
        minimum = reserve_check["minimum_projected_balance"]
        return RiskResult(
            user_id=forecast.user_id, status=status, score=score, required_reserve=reserve,
            minimum_projected_balance=minimum, minimum_balance_date=min_date,
            reserve_breached=not reserve_check["reserve_maintained"],
            breach_days=breach["breach_days"], first_breach_date=breach["first_breach_date"],
            max_shortfall=breach["max_shortfall"],
            explanation=explain(status, reserve, minimum, min_date, breach, len(projected)),
            recommendations=recommend(projected, reserve, breach, status),
        )
