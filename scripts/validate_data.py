"""Validate the raw datasets. Exit code 1 on structural errors."""
import sys

from flow_cast.common.exceptions import DataValidationError
from flow_cast.data.loader import load_all
from flow_cast.data.validator import validate_all


def main() -> int:
    try:
        results = validate_all(load_all())
    except DataValidationError as exc:
        print(f"FAILED: {exc}")
        return 1
    for name, warnings in results.items():
        print(f"{name}: OK" + (f" ({len(warnings)} warnings)" if warnings else ""))
        for w in warnings:
            print(f"  - {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
