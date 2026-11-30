"""Train baselines and candidate models, save the selected model to artifacts/."""
import json

from flow_cast.pipeline.training_pipeline import run_training


def main() -> None:
    report = run_training(save=True)
    print(json.dumps(report["metrics"], indent=2))
    print(f"Selected: {report['selected_model']} | best baseline: {report['best_baseline']} | "
          f"beats it: {report['selected_beats_best_baseline']} "
          f"(MAE {report['improvement_mae_pct']:+.1f}%)")


if __name__ == "__main__":
    main()
