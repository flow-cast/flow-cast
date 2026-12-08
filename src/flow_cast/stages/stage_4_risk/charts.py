"""Stage 4 charts. Every function returns a matplotlib Figure; saving is the caller's job.

Risk statuses always use the fixed status colours and are always labelled in text, so the
status is never conveyed by colour alone.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from flow_cast.common.constants import RISK_STATUSES

BALANCE = "#257de0"
RESERVE = "#191919"
BREACH = "#dc3c3d"
NEUTRAL = "#666666"
STATUS_COLORS = {"LOW": "#0aac23", "MEDIUM": "#fbb315", "HIGH": "#f18a59", "CRITICAL": "#dc3c3d"}


def _style(ax):
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_balance_vs_reserve(projected: pd.DataFrame, reserve: float, title: str):
    """Projected balance path, the reserve line, and shaded below-reserve days."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    dates, bal = projected["date"], projected["projected_balance"]
    ax.plot(dates, bal, color=BALANCE, linewidth=2, marker="o", markersize=3,
            label="Projected balance")
    ax.axhline(reserve, color=RESERVE, linestyle="--", linewidth=1.2,
               label=f"Minimum reserve (${reserve:,.0f})")
    below = bal < reserve
    ax.fill_between(dates, bal, reserve, where=below, color=BREACH, alpha=0.25, step=None,
                    interpolate=True, label="Below reserve")
    if (bal < 0).any():
        ax.axhline(0, color=NEUTRAL, linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Forecast date")
    ax.set_ylabel("Projected balance ($)")
    ax.legend(loc="best", frameon=False)
    _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_histogram(values, title: str, xlabel: str, ylabel: str = "Users", bins=20,
                   vlines: dict | None = None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(values, bins=bins, color=BALANCE, edgecolor="white", linewidth=1)
    for label, x in (vlines or {}).items():
        ax.axvline(x, color=NEUTRAL, linestyle=":", linewidth=1)
        ax.text(x, ax.get_ylim()[1] * 0.95, f" {label}", color=NEUTRAL, fontsize=8, va="top")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_status_counts(statuses: pd.Series, title: str):
    counts = statuses.value_counts().reindex(RISK_STATUSES, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(counts.index, counts.values, color=[STATUS_COLORS[s] for s in counts.index],
                  edgecolor="white", linewidth=2)
    ax.bar_label(bars, labels=[str(v) for v in counts.values], padding=2, color="#191919")
    ax.set_title(title)
    ax.set_ylabel("Count")
    _style(ax)
    fig.tight_layout()
    return fig


def plot_by_status(summary: pd.DataFrame, column: str, title: str, ylabel: str):
    """One dot per user, grouped by status (strip plot)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rng = np.random.default_rng(0)                      # fixed jitter, deterministic figure
    for i, status in enumerate(RISK_STATUSES):
        vals = summary.loc[summary["status"] == status, column]
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(vals)), vals, s=36,
                   color=STATUS_COLORS[status], edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(RISK_STATUSES)), RISK_STATUSES)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_weight_sensitivity(curves: dict[str, pd.DataFrame], title: str, thresholds: dict):
    """Score as each weight varies (others rescaled so weights sum to 1)."""
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (name, df), color in zip(curves.items(), colors):
        ax.plot(df["weight"], df["score"], color=color, linewidth=2, marker="o", markersize=5,
                label=name)
    for status, t in thresholds.items():
        if t > 0:
            ax.axhline(t, color=NEUTRAL, linestyle=":", linewidth=1)
            ax.text(1.0, t, f" {status}", color=NEUTRAL, fontsize=8, va="bottom", ha="right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.set_title(title)
    ax.set_xlabel("Weight of the varied component")
    ax.set_ylabel("Risk score")
    ax.legend(title="Varied component", frameon=False)
    _style(ax)
    fig.tight_layout()
    return fig
