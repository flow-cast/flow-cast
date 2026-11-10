"""Stage 1 charts. Every function returns a matplotlib Figure; saving is the caller's job."""
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_category_counts(category_counts: dict):
    """Transactions per category (shows class imbalance)."""
    counts = pd.Series(category_counts).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(counts.index, counts.values, color="#4c72b0")
    ax.set_title("Transactions per category")
    ax.set_ylabel("Number of transactions")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def plot_spending_by_category(category_spending: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(category_spending["category"], category_spending["total"], color="#55a868")
    ax.set_title("Spending by category")
    ax.set_ylabel("Total spent ($)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def plot_spending_distribution(category_spending: pd.DataFrame):
    """Doughnut chart of each category's share of spending."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(
        category_spending["total"], labels=category_spending["category"],
        autopct="%1.1f%%", pctdistance=0.8, wedgeprops={"width": 0.4},
    )
    ax.set_title("Spending distribution")
    fig.tight_layout()
    return fig


def plot_amount_distribution(expense_amounts: pd.Series):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(expense_amounts, bins=40, color="#c44e52")
    ax.set_yscale("log")  # a few large amounts would otherwise hide the rest
    ax.set_title("Expense amount distribution")
    ax.set_xlabel("Amount ($)")
    ax.set_ylabel("Transactions (log scale)")
    fig.tight_layout()
    return fig


def plot_spending_over_time(daily_spending: pd.Series):
    """Weekly spending line chart from a daily spending series."""
    weekly = daily_spending.resample("W").sum()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(weekly.index, weekly.values, color="#8172b2")
    ax.set_title("Weekly spending")
    ax.set_ylabel("Spent ($)")
    fig.tight_layout()
    return fig


def plot_model_metrics(metrics: dict):
    names = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(labels, [metrics[n] for n in names], color="#4c72b0")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_title("Model performance (test set)")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(metrics: dict):
    matrix = np.array(metrics["confusion_matrix"])
    names = metrics["class_names"]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    for row in range(len(names)):
        for col in range(len(names)):
            ax.text(col, row, matrix[row, col], ha="center", va="center", fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    return fig
