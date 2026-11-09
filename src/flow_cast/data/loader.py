"""Read raw datasets. Raw files are read-only: nothing here writes to data/raw."""
from pathlib import Path

import pandas as pd

from flow_cast.common.exceptions import DataValidationError
from flow_cast.common.paths import load_config, project_path


def dataset_path(name: str) -> Path:
    cfg = load_config("data_config")
    if name not in cfg["datasets"]:
        raise DataValidationError(f"Unknown dataset '{name}'")
    return project_path(cfg["paths"]["raw_dir"]) / cfg["datasets"][name]


def load_dataset(name: str, path: Path | None = None) -> pd.DataFrame:
    """Load one dataset by name, parsing its configured date columns."""
    cfg = load_config("data_config")
    path = path or dataset_path(name)
    if not path.exists():
        raise DataValidationError(f"Dataset file not found: {path}")
    return pd.read_csv(path, parse_dates=cfg["date_columns"].get(name, []))


def load_all() -> dict[str, pd.DataFrame]:
    cfg = load_config("data_config")
    return {name: load_dataset(name) for name in cfg["datasets"]}
