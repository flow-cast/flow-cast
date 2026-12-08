"""End-to-end inference: validate -> preprocess -> Stage 1 -> 2 -> 3 -> 4."""
import pandas as pd

from flow_cast.common.exceptions import UserDataNotFoundError, UserNotFoundError
from flow_cast.data.loader import load_all
from flow_cast.pipeline.stage_pipeline import StagePipeline
from flow_cast.pipeline.workflow_context import WorkflowContext
from flow_cast.preprocessing.pipeline import preprocess_datasets
from flow_cast.stages.stage_2_insights.schemas import InsightsResult
from flow_cast.stages.stage_3_forecasting.historical_cashflow import (
    build_historical_cashflow,
    current_balances,
)
from flow_cast.stages.stage_3_forecasting.schemas import ForecastResult


class InferencePipeline:
    """Loads and cleans the datasets once, then serves any number of users."""

    def __init__(self, datasets: dict[str, pd.DataFrame] | None = None, stage_pipeline: StagePipeline | None = None):
        self._setup(preprocess_datasets(datasets if datasets is not None else load_all()),
                    stage_pipeline)

    @classmethod
    def from_cleaned(cls, data: dict[str, pd.DataFrame],
                     stage_pipeline: StagePipeline | None = None) -> "InferencePipeline":
        """Serve already-cleaned datasets (e.g. an uploaded file); reuse a loaded StagePipeline."""
        pipeline = cls.__new__(cls)
        pipeline._setup(data, stage_pipeline)
        return pipeline

    def _setup(self, data: dict[str, pd.DataFrame], stage_pipeline: StagePipeline | None) -> None:
        self.data = data
        self.daily = build_historical_cashflow(self.data["transactions"])
        self.balances = current_balances(self.data["transactions"])
        self.stages = stage_pipeline or StagePipeline()

    def user_ids(self) -> list[str]:
        return sorted(self.data["user_profiles"]["user_id"])

    def profile(self, user_id: str) -> dict:
        row = self.data["user_profiles"].query("user_id == @user_id")
        if row.empty:
            raise UserNotFoundError(f"Unknown user '{user_id}'")
        return row.iloc[0].to_dict()

    def current_balance(self, user_id: str) -> float:
        """Latest real checking balance (the starting point of the projection)."""
        balance = self.balances.get(user_id)
        if balance is None or pd.isna(balance):
            raise UserDataNotFoundError(f"No current checking balance for user '{user_id}'")
        return float(balance)

    def run_forecast(self, user_id: str, forecast_days: int | None = None) -> ForecastResult:
        """Stage 3 only, strict: raises instead of falling back to a baseline."""
        self.profile(user_id)   # 404 for unknown users
        self.stages.stage3.require_model()
        return self.stages.stage3.run(
            user_id, self.daily, self.data["schedule"], self.data["user_profiles"],
            self.current_balance(user_id), horizon=forecast_days, require_model=True,
        )

    def run(self, user_id: str, horizon: int | None = None) -> WorkflowContext:
        profile = self.profile(user_id)
        ctx = WorkflowContext(
            user_id=user_id,
            transactions=self.data["transactions"],
            current_balance=self.current_balance(user_id),
            minimum_reserve=profile["minimum_reserve"],
        )
        return self.stages.run(ctx, self.daily, self.data["schedule"], self.data["user_profiles"],
                               horizon=horizon)

    def run_insights(self, user_id: str, days: int | None = None) -> InsightsResult:
        """Stages 1-2 only, for a dashboard period of the last `days` days.

        Stage 1 is called exactly as before; Stage 2 still sees the full history.
        """
        profile = self.profile(user_id)
        categorized = self.stages.stage1.run(self.data["transactions"], user_id, days=days)
        return self.stages.stage2.run(categorized, history=self.data["transactions"],
                                      minimum_reserve=profile["minimum_reserve"])
