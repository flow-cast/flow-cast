"""Stage 3 orchestration: features -> forecast -> balance projection."""
import pandas as pd

from flow_cast.common.exceptions import ModelNotFoundError
from flow_cast.common.logging import get_logger
from flow_cast.models.model_loader import load_forecasting_model
from flow_cast.stages.stage_3_forecasting.balance_projection import project_balance, summarize_projection
from flow_cast.stages.stage_3_forecasting.predict import predict_user
from flow_cast.stages.stage_3_forecasting.schemas import ForecastResult

logger = get_logger(__name__)


class ForecastService:
    def __init__(self, load_model: bool = True):
        self.model, self.model_name = None, None
        if load_model:
            try:
                self.model, meta = load_forecasting_model()
                self.model_name = meta["model_name"]
            except ModelNotFoundError:
                logger.warning("No trained model found; forecasts will use the baseline")

    def run(
        self, user_id: str, daily: pd.DataFrame, schedule: pd.DataFrame,
        profiles: pd.DataFrame, current_balance: float,
    ) -> ForecastResult:
        forecast, used = predict_user(daily, schedule, profiles, user_id, self.model, self.model_name)
        projected = project_balance(forecast, current_balance)
        return ForecastResult(user_id, current_balance, projected,
                              summarize_projection(projected, current_balance), used)
