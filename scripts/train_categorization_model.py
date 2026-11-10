"""Stage 1 ML life cycle: EDA -> train -> evaluate -> tune -> save model, metrics and charts.

Run from the project root:  python scripts/train_categorization_model.py
"""
from flow_cast.common.paths import load_config, project_path
from flow_cast.common.utils import save_json
from flow_cast.data.loader import load_all
from flow_cast.preprocessing.pipeline import preprocess_datasets
from flow_cast.stages.stage_1_categorization import charts, eda
from flow_cast.stages.stage_1_categorization.category_aggregator import aggregate_by_category
from flow_cast.stages.stage_1_categorization.category_model import save_model, train_and_evaluate
from flow_cast.stages.stage_1_categorization.transaction_classifier import TransactionClassifier


def save_figure(fig, name: str, figures_dir) -> None:
    fig.savefig(figures_dir / f"{name}.png", dpi=120)


def main() -> None:
    cfg = load_config("categorization_config")["ml_model"]
    figures_dir = project_path(cfg["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    transactions = preprocess_datasets(load_all())["transactions"]
    classified = TransactionClassifier().classify(transactions)
    expenses = classified[classified["flow_class"] == "expense"]

    # --- EDA ---
    summary = eda.summarize_transactions(transactions)
    print(f"Rows: {summary['rows']:,}  Users: {summary['users']}  Dates: {summary['date_range']}")
    print(f"Imbalance (largest/smallest expense category): "
          f"{eda.class_imbalance_ratio(expenses['category'].value_counts().to_dict()):.1f}x")
    save_figure(charts.plot_category_counts(expenses["category"].value_counts().to_dict()), "category_counts", figures_dir)
    save_figure(charts.plot_spending_by_category(aggregate_by_category(classified)), "spending_by_category", figures_dir)
    save_figure(charts.plot_amount_distribution(expenses["amount"]), "amount_distribution", figures_dir)

    # --- Train, evaluate, tune ---
    result = train_and_evaluate(expenses)
    for name in ("baseline_metrics", "tuned_metrics"):
        m = result[name]
        print(f"{name:17s} acc={m['accuracy']:.3f} precision={m['precision_weighted']:.3f} "
              f"recall={m['recall_weighted']:.3f} f1={m['f1_weighted']:.3f}")
    print(f"Final model: {result['final_model_name']}  best params: {result['best_params']}")

    # --- Save ---
    save_model(result["final_model"])
    final_metrics = result["tuned_metrics" if result["final_model_name"] == "tuned" else "baseline_metrics"]
    save_json(
        {
            "final_model": result["final_model_name"],
            "best_params": result["best_params"],
            "train_size": result["train_size"],
            "test_size": result["test_size"],
            "baseline": result["baseline_metrics"],
            "tuned": result["tuned_metrics"],
            "accuracy": final_metrics["accuracy"],
            "precision_weighted": final_metrics["precision_weighted"],
            "recall_weighted": final_metrics["recall_weighted"],
            "f1_weighted": final_metrics["f1_weighted"],
        },
        project_path(cfg["metrics_path"]),
    )
    save_figure(charts.plot_model_metrics(final_metrics), "model_metrics", figures_dir)
    save_figure(charts.plot_confusion_matrix(final_metrics), "confusion_matrix", figures_dir)
    print(f"Saved model, metrics and charts (figures in {figures_dir})")


if __name__ == "__main__":
    main()
