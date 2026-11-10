"""Print Stage 1 categorization for one user in the terminal.

Usage:  python scripts/show_categorization.py --user-id U001 [--days 30]
"""
import argparse

from flow_cast.data.loader import load_dataset
from flow_cast.preprocessing.pipeline import preprocess_datasets
from flow_cast.stages.stage_1_categorization.category_model import load_model_metrics
from flow_cast.stages.stage_1_categorization.service import CategorizationService


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-id", default="U001")
    parser.add_argument("--days", type=int, default=None, help="only the last N days")
    args = parser.parse_args()

    transactions = preprocess_datasets({"transactions": load_dataset("transactions")})["transactions"]
    result = CategorizationService(model_metrics=load_model_metrics()).run(
        transactions, args.user_id, days=args.days
    )

    print(f"User {result.user_id}   {result.period['start']} to {result.period['end']}")
    print(f"Total expenses: ${result.summary['total_spending']:,.2f}\n")
    print(f"{'Category':<16}{'Amount':>12}{'Percent':>10}{'Txns':>7}")
    for row in result.category_spending.itertuples():
        print(f"{row.category:<16}{row.total:>12,.2f}{row.percentage:>9.2f}%{row.transaction_count:>7}")
    top = result.top_category
    print(f"\nTop category: {top['name']} (${top['amount']:,.2f}, {top['percentage']:.2f}%)")

    if result.model_metrics:
        m = result.model_metrics
        print(f"\nML model ({m['final_model']}): accuracy={m['accuracy']:.3f} "
              f"precision={m['precision_weighted']:.3f} recall={m['recall_weighted']:.3f} f1={m['f1_weighted']:.3f}")
    else:
        print("\nML model: not trained (run scripts/train_categorization_model.py)")


if __name__ == "__main__":
    main()
