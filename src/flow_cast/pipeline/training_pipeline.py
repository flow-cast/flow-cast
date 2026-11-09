"""Training workflow: load -> validate -> preprocess -> features -> split -> baselines -> models -> save."""
from flow_cast.common.logging import get_logger
from flow_cast.data.loader import load_all
from flow_cast.preprocessing.pipeline import preprocess_datasets
from flow_cast.stages.stage_3_forecasting.train import train_forecasting_model

logger = get_logger(__name__)


def run_training(save: bool = True) -> dict:
    cleaned = preprocess_datasets(load_all())   # validates, then cleans
    report = train_forecasting_model(cleaned, save=save)
    logger.info("Selected model: %s (beats baseline: %s)", report["selected_model"],
                report["selected_beats_best_baseline"])
    return report
