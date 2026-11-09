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
    ) -> WorkflowContext:
        ctx.categorized = self.stage1.run(ctx.transactions, ctx.user_id)
        ctx.insights = self.stage2.run(ctx.categorized)
        ctx.forecast = self.stage3.run(ctx.user_id, daily, schedule, profiles, ctx.current_balance)
        ctx.risk = self.stage4.run(ctx.forecast, ctx.minimum_reserve)
        return ctx
