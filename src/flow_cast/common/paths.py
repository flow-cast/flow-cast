"""Project paths and config loading."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "configs"


def project_path(relative: str | Path) -> Path:
    """Resolve a config-relative path against the project root."""
    return PROJECT_ROOT / relative


def load_config(name: str) -> dict:
    """Load configs/<name>.yaml (name given without extension)."""
    with open(CONFIG_DIR / f"{name}.yaml") as fh:
        return yaml.safe_load(fh)
