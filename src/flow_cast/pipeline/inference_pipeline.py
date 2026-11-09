"""End-to-end inference: validate -> preprocess -> Stage 1 -> 2 -> 3 -> 4."""
import pandas as pd

from flow_cast.common.exceptions import UserNotFoundError
from flow_cast.data.loader import load_all
from flow_cast.pipeline.stage_pipeline import StagePipeline
from flow_cast.pipeline.workflow_context import WorkflowContext
from flow_cast.preprocessing.pipeline import preprocess_datasets
from flow_cast.stages.stage_3_forecasting.historical_cashflow import build_historical_cashflow, current_balances


class InferencePipeline:
    """Loads and cleans the datasets once, then serves any number of users."""

    def __init__(self, datasets: dict[str, pd.DataFrame] | None = None, stage_pipeline: StagePipeline | None = None):
        self.data = preprocess_datasets(datasets if datasets is not None else load_all())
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

    def run(self, user_id: str) -> WorkflowContext:
        profile = self.profile(user_id)
        ctx = WorkflowContext(
            user_id=user_id,
            transactions=self.data["transactions"],
            current_balance=float(self.balances[user_id]),
            minimum_reserve=profile["minimum_reserve"],
        )
        return self.stages.run(ctx, self.daily, self.data["schedule"], self.data["user_profiles"])
