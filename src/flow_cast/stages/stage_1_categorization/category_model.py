"""Simple ML categorizer: TF-IDF on merchant + description -> Logistic Regression.

Follows the README life cycle: split, baseline, evaluate, tune a few parameters
with cross-validation on the training set only, then one final test evaluation.
"""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from flow_cast.common.exceptions import ModelNotFoundError
from flow_cast.common.paths import load_config, project_path
from flow_cast.stages.stage_1_categorization.category_resolver import transaction_text

MIN_SAMPLES_PER_CATEGORY = 2  # a stratified split needs at least this many per class


def build_pipeline(C: float = 1.0, ngram_range=(1, 1)) -> Pipeline:
    """TF-IDF is part of the pipeline so it is only ever fitted on training data."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=tuple(ngram_range))),
        ("classifier", LogisticRegression(C=C, max_iter=1000)),
    ])


def prepare_training_data(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Text input and category label. The label itself is never used as an input."""
    labelled = df[df["category"].notna()]
    texts = transaction_text(labelled)
    labels = labelled["category"].astype(str)

    # Drop categories too rare to split, instead of letting the split crash.
    counts = labels.value_counts()
    keep = labels.isin(counts[counts >= MIN_SAMPLES_PER_CATEGORY].index)
    return texts[keep], labels[keep]


def evaluate(model, texts: pd.Series, labels: pd.Series) -> dict:
    """Accuracy, weighted precision/recall/F1 and the confusion matrix."""
    predicted = model.predict(texts)
    class_names = sorted(labels.unique())
    return {
        "accuracy": accuracy_score(labels, predicted),
        "precision_weighted": precision_score(labels, predicted, average="weighted", zero_division=0),
        "recall_weighted": recall_score(labels, predicted, average="weighted", zero_division=0),
        "f1_weighted": f1_score(labels, predicted, average="weighted", zero_division=0),
        "f1_macro": f1_score(labels, predicted, average="macro", zero_division=0),
        "class_names": class_names,
        "confusion_matrix": confusion_matrix(labels, predicted, labels=class_names).tolist(),
    }


def train_and_evaluate(df: pd.DataFrame, config: dict | None = None) -> dict:
    """Train a baseline and a tuned model; return both with their test metrics.

    Both models are scored on the same held-out test set, which is used once.
    """
    cfg = (config or load_config("categorization_config"))["ml_model"]
    texts, labels = prepare_training_data(df)
    train_x, test_x, train_y, test_y = train_test_split(
        texts, labels, test_size=cfg["test_size"], random_state=cfg["random_state"], stratify=labels
    )

    baseline = build_pipeline(**cfg["baseline"]).fit(train_x, train_y)

    # YAML gives lists; scikit-learn wants tuples for ngram_range.
    grid = {name: [tuple(v) if isinstance(v, list) else v for v in values]
            for name, values in cfg["tuning_grid"].items()}
    search = GridSearchCV(build_pipeline(), grid, cv=cfg["cv_folds"], scoring="f1_weighted")
    search.fit(train_x, train_y)  # cross-validation happens inside the training set
    tuned = search.best_estimator_

    baseline_metrics = evaluate(baseline, test_x, test_y)
    tuned_metrics = evaluate(tuned, test_x, test_y)

    # Pick by weighted F1; on a tie prefer the simpler baseline.
    use_tuned = tuned_metrics["f1_weighted"] > baseline_metrics["f1_weighted"]
    return {
        "final_model": tuned if use_tuned else baseline,
        "final_model_name": "tuned" if use_tuned else "baseline",
        "best_params": search.best_params_,
        "baseline_metrics": baseline_metrics,
        "tuned_metrics": tuned_metrics,
        "train_size": len(train_x),
        "test_size": len(test_x),
        "category_counts": labels.value_counts().to_dict(),
    }


def save_model(model) -> None:
    path = project_path(load_config("categorization_config")["ml_model"]["artifact_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model():
    path = project_path(load_config("categorization_config")["ml_model"]["artifact_path"])
    if not path.exists():
        raise ModelNotFoundError(f"No categorization model at {path}; run scripts/train_categorization_model.py")
    return joblib.load(path)


def load_model_metrics() -> dict | None:
    """Metrics saved by the last training run, or None if no model was trained."""
    from flow_cast.common.utils import load_json

    path = project_path(load_config("categorization_config")["ml_model"]["metrics_path"])
    return load_json(path) if path.exists() else None
