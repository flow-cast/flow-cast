"""Stage 3 orchestration: features -> forecast -> balance projection."""
import pandas as pd

from flow_cast.common.exceptions import (
    FlowCastError,
    InferenceError,
    InsufficientHistoryError,
    InvalidRequestError,
    UserDataNotFoundError,
)
from flow_cast.common.logging import get_logger
from flow_cast.common.paths import load_config
from flow_cast.models.model_loader import load_forecasting_model
from flow_cast.stages.stage_3_forecasting.balance_projection import (
    project_balance,
    summarize_projection,
)
from flow_cast.stages.stage_3_forecasting.forecast_features import feature_columns
from flow_cast.stages.stage_3_forecasting.predict import predict_user
from flow_cast.stages.stage_3_forecasting.schemas import ForecastResult

logger = get_logger(__name__)


class ForecastService:
    def __init__(self, load_model: bool = True, config: dict | None = None):
        self.config = config or load_config("model_config")
        self.model, self.metadata, self.model_error = None, None, None
        if load_model:
            try:
                self.model, self.metadata = load_forecasting_model(
                    feature_columns(self.config), self.config)
            except FlowCastError as exc:   # missing artifact or feature-schema mismatch
                self.model_error = exc
                logger.warning("Forecast model unavailable: %s", exc)

    def require_model(self) -> None:
        """Raise the reason the trained model cannot be used (never fabricate a forecast)."""
        if self.model is None:
            raise self.model_error or InferenceError("No forecasting model is loaded")

    def run(
        self, user_id: str, daily: pd.DataFrame, schedule: pd.DataFrame,
        profiles: pd.DataFrame, current_balance: float, horizon: int | None = None,
        require_model: bool = False,
    ) -> ForecastResult:
        """`require_model=False` allows the clearly labelled baseline fallback."""
        cfg = self.config["forecast"]
        horizon = cfg["horizon_days"] if horizon is None else horizon
        if not 1 <= horizon <= cfg["horizon_days"]:
            raise InvalidRequestError(f"forecast_days must be between 1 and {cfg['horizon_days']}")
        history_days = int((daily["user_id"] == user_id).sum())
        if history_days == 0:
            raise UserDataNotFoundError(f"No transaction history for user '{user_id}'")
        if history_days < cfg["min_history_days"]:
            raise InsufficientHistoryError(
                f"User '{user_id}' has {history_days} days of history; "
                f"{cfg['min_history_days']} are required")
        if current_balance is None or pd.isna(current_balance):
            raise UserDataNotFoundError(f"No current checking balance for user '{user_id}'")
        if require_model:
            self.require_model()

        try:
            forecast = predict_user(daily, schedule, profiles, user_id, self.model, horizon,
                                    self.config)
        except FlowCastError:
            raise
        except Exception as exc:
            logger.exception("Forecast failed for user %s", user_id)
            raise InferenceError(f"Forecast generation failed: {exc}") from exc

        used = (self.metadata["model_name"] if self.model is not None
                else f"baseline:{self.config['baseline']['fallback']}")
        projected = project_balance(forecast, current_balance)
        logger.info("Forecast for %s: %d days using %s", user_id, horizon, used)
        return ForecastResult(user_id, current_balance, projected,
                              summarize_projection(projected, current_balance), used)
