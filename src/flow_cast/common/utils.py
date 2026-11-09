"""Small helpers shared across layers."""
import json
from pathlib import Path

import numpy as np


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def load_json(path: Path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return str(value)


def round_money(value: float) -> float:
    return round(float(value), 2)
