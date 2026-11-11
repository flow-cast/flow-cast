"""Stage 2 orchestration.

Two periods are kept apart (README trap #7):
- analysis history: the user's full history up to the end of the displayed period.
  Recurring payments, anomaly baselines and month-over-month trends need it; a 30-day
  slice has too few points (U001: 0 recurring / 0 anomalies vs 4 / 4 on full history).
- display period: what the dashboard shows (Stage 1's period). Totals such as income
  vs spending, the top category, reserve days and the anomaly list are reported for it.

Nothing after the display period's end is ever used, so no future data leaks in.
Stage 1 code is reused as-is (filters + TransactionClassifier); it is not modified.
"""
import pandas as pd

from flow_cast.common.paths import load_config
from flow_cast.stages.stage_1_categorization import filters
from flow_cast.stages.stage_1_categorization.schemas import CategorizationResult
from flow_cast.stages.stage_1_categorization.transaction_classifier import TransactionClassifier
from flow_cast.stages.stage_2_insights import insight_generator as gen
from flow_cast.stages.stage_2_insights.anomaly_detection import detect_anomalies
from flow_cast.stages.stage_2_insights.income_spending_analysis import analyze_income_vs_spending
from flow_cast.stages.stage_2_insights.period_comparison import (
    compare_last_two_months,
    compare_windows,
)
from flow_cast.stages.stage_2_insights.phrasing import Phraser
from flow_cast.stages.stage_2_insights.recurring_payments import detect_recurring
from flow_cast.stages.stage_2_insights.reserve_pressure import analyze_reserve_pressure
from flow_cast.stages.stage_2_insights.schemas import InsightsResult
from flow_cast.stages.stage_2_insights.spending_trends import monthly_trend


class InsightsService:
    def __init__(self, config: dict | None = None, classifier: TransactionClassifier | None = None):
        self.config = config or load_config("insights_config")
        self.classifier = classifier or TransactionClassifier()
        self.category_groups = load_config("categorization_config")["category_groups"]

    def user_history(self, transactions: pd.DataFrame, user_id: str) -> pd.DataFrame:
        """Same rules as Stage 1 (one user, checking account only, flow classes), no date filter."""
        txns = filters.filter_checking(filters.filter_user(transactions, user_id))
        return self.classifier.classify(txns).sort_values("transaction_date", kind="stable")

    def run(self, categorized: CategorizationResult, history: pd.DataFrame | None = None,
            minimum_reserve: float | None = None, seed: str | int | None = None) -> InsightsResult:
        """Build insights for one user.

        `history`: all transactions (any users); the user's full history is taken from it.
        If omitted, Stage 1's (possibly period-filtered) rows are used, as before.
        `seed`: wording seed; defaults to the config value, else today's date.
        """
        cfg = self.config
        user_id = categorized.user_id
        hist = self.user_history(history, user_id) if history is not None else categorized.transactions

        start = pd.Timestamp(categorized.period["start"])
        end = pd.Timestamp(categorized.period["end"])
        hist = hist[hist["transaction_date"] <= end]          # never look past the displayed period
        in_period = hist[hist["transaction_date"] >= start]

        # ---- numbers
        monthly = monthly_trend(hist)
        changes = compare_last_two_months(hist, cfg)
        windows = compare_windows(hist, end, cfg)
        recurring = detect_recurring(hist, cfg)
        anomalies = detect_anomalies(hist, recurring, cfg)    # baseline from full history...
        anomalies = anomalies[anomalies["transaction_date"] >= start].reset_index(drop=True)  # ...listed for the period
        income_vs_spending = analyze_income_vs_spending(in_period)
        reserve = analyze_reserve_pressure(hist, minimum_reserve, start, end)

        # ---- structured insights, then wording
        phraser = Phraser(user_id, seed if seed is not None else cfg["wording"]["seed"])
        pc = cfg["period_comparison"]
        cards = gen.rank_insights([
            *gen.income_vs_spending_insight(income_vs_spending, categorized.period, phraser),
            *gen.reserve_insight(reserve, phraser),
            *gen.top_category_insight(categorized.category_spending, self.category_groups, phraser),
            *gen.category_change_insights(changes, pc["max_category_changes"], phraser),
            *gen.window_insight(windows, pc, phraser),
            *gen.recurring_insight(recurring, hist, phraser),
            *gen.anomaly_insights(anomalies, cfg["anomaly"]["max_reported"], phraser),
        ])
        top_n = cfg["ranking"]["top_n"]
        if cfg["wording"]["llm_rephrase"]:
            gen.rephrase_top(cards, top_n, cfg["wording"]["llm_model"])

        return InsightsResult(
            user_id=user_id,
            monthly_trend=monthly,
            category_changes=changes,
            recurring_payments=recurring,
            anomalies=anomalies,
            income_vs_spending=income_vs_spending,
            insights=[c.headline for c in cards[:top_n]],
            cards=cards,
            period_comparisons=windows,
            reserve_pressure=reserve,
            analysis_period={"start": str(hist["transaction_date"].min().date()), "end": str(end.date())},
            display_period=categorized.period,
            disclaimer=cfg["disclaimer"],
        )
