"""Train baselines and candidate models, save the selected model to artifacts/."""
import json

from flow_cast.pipeline.training_pipeline import run_training


def main() -> None:
    report = run_training(save=True)
    print(json.dumps(report["metrics"], indent=2))
    print(f"Selected: {report['selected_model']} | beats best baseline: {report['selected_beats_best_baseline']}")


if __name__ == "__main__":
    main()
