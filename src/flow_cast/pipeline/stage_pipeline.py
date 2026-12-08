"""Runs the four stages in order, each reading from / writing to the WorkflowContext."""
import pandas as pd

from flow_cast.pipeline.workflow_context import WorkflowContext
from flow_cast.stages.stage_1_categorization.service import CategorizationService
from flow_cast.stages.stage_2_insights.service import InsightsService
from flow_cast.stages.stage_3_forecasting.service import ForecastService
from flow_cast.stages.stage_4_risk.service import RiskService


class StagePipeline:
    def __init__(self, forecast_service: ForecastService | None = None):
        self.stage1 = CategorizationService()
        self.stage2 = InsightsService()
        self.stage3 = forecast_service or ForecastService()
        self.stage4 = RiskService()

    def run(
        self, ctx: WorkflowContext, daily: pd.DataFrame, schedule: pd.DataFrame, profiles: pd.DataFrame,
        horizon: int | None = None,
    ) -> WorkflowContext:
        ctx.categorized = self.stage1.run(ctx.transactions, ctx.user_id)
        # Stage 2 gets the full transaction history so detection is not limited to the
        # displayed period, plus the reserve for the reserve-pressure insight.
        ctx.insights = self.stage2.run(ctx.categorized, history=ctx.transactions,
                                       minimum_reserve=ctx.minimum_reserve)
        ctx.forecast = self.stage3.run(ctx.user_id, daily, schedule, profiles, ctx.current_balance,
                                       horizon=horizon)
        # The schedule only lets Stage 4 name the real bill behind a projected shortfall.
        ctx.risk = self.stage4.run(ctx.forecast, ctx.minimum_reserve, schedule=schedule,
                                   user_id=ctx.user_id)
        return ctx
