"""Print the metrics saved by the last training run (artifacts/metadata/forecast_metrics.json)."""
import sys

from flow_cast.common.paths import load_config, project_path
from flow_cast.common.utils import load_json
from flow_cast.stages.stage_3_forecasting.evaluation import comparison_table


def main() -> int:
    path = project_path(load_config("model_config")["artifacts"]["metrics_path"])
    if not path.exists():
        print("No metrics found; run scripts/train_forecasting_model.py first.")
        return 1
    report = load_json(path)
    columns = ["mae", "rmse", "r2", "relative_score", "improvement_vs_best_baseline_pct",
               "window_net_mae"]
    print(comparison_table(report["metrics"])[columns].astype(float).round(2).to_string())
    print(f"\nselected: {report['selected_model']} | best baseline: {report['best_baseline']} "
          f"| beats it: {report['selected_beats_best_baseline']} "
          f"(MAE {report['improvement_mae_pct']:+.1f}%)")
    print(f"relative_score = {report['relative_score_definition']}")
    print(f"split: {report['split']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
