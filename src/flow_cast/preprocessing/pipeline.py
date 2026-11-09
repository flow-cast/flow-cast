"""Validate -> clean -> write interim/processed datasets."""
import pandas as pd

from flow_cast.common.logging import get_logger
from flow_cast.common.paths import load_config, project_path
from flow_cast.data.cleaner import clean_dataset
from flow_cast.data.loader import load_all
from flow_cast.data.validator import validate_all
from flow_cast.preprocessing.categorical import normalize_text

logger = get_logger(__name__)


def preprocess_datasets(datasets: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Validate (raising on structural errors) and clean every dataset."""
    for name, warnings in validate_all(datasets).items():
        for w in warnings:
            logger.warning(w)
    cleaned = {name: clean_dataset(df, name) for name, df in datasets.items()}
    cleaned["transactions"] = normalize_text(cleaned["transactions"], ["category", "description"])
    return cleaned


def run_preprocessing(write: bool = True) -> dict[str, pd.DataFrame]:
    """Raw -> interim (cleaned) -> processed. data/raw is never modified."""
    cleaned = preprocess_datasets(load_all())
    if write:
        paths = load_config("data_config")["paths"]
        for stage_dir in ("interim_dir", "processed_dir"):
            out_dir = project_path(paths[stage_dir])
            out_dir.mkdir(parents=True, exist_ok=True)
            for name, df in cleaned.items():
                df.to_csv(out_dir / f"cleaned_{name}.csv", index=False)
        logger.info("Wrote cleaned datasets to interim/ and processed/")
    return cleaned
