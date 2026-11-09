"""Print the metrics saved by the last training run (artifacts/metadata/forecast_metrics.json)."""
import sys

from flow_cast.common.paths import load_config, project_path
from flow_cast.common.utils import load_json


def main() -> int:
    path = project_path(load_config("model_config")["artifacts"]["metrics_path"])
    if not path.exists():
        print("No metrics found; run scripts/train_forecasting_model.py first.")
        return 1
    report = load_json(path)
    print(f"{'model':32s} {'MAE':>9s} {'RMSE':>9s} {'dir.acc':>8s}")
    for name, m in sorted(report["metrics"].items(), key=lambda kv: kv[1]["mae"]):
        print(f"{name:32s} {m['mae']:9.2f} {m['rmse']:9.2f} {m['directional_accuracy']:8.3f}")
    print(f"split: {report['split']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
