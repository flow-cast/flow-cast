"""Stage 2 orchestration."""
from flow_cast.stages.stage_1_categorization.schemas import CategorizationResult
from flow_cast.stages.stage_2_insights.anomaly_detection import detect_anomalies
from flow_cast.stages.stage_2_insights.income_spending_analysis import analyze_income_vs_spending
from flow_cast.stages.stage_2_insights.insight_generator import generate_insights
from flow_cast.stages.stage_2_insights.period_comparison import compare_last_two_months
from flow_cast.stages.stage_2_insights.recurring_payments import detect_recurring
from flow_cast.stages.stage_2_insights.schemas import InsightsResult
from flow_cast.stages.stage_2_insights.spending_trends import monthly_trend


class InsightsService:
    def run(self, categorized: CategorizationResult) -> InsightsResult:
        txns = categorized.transactions
        monthly = monthly_trend(txns)
        changes = compare_last_two_months(txns)
        recurring = detect_recurring(txns)
        anomalies = detect_anomalies(txns)
        income_vs_spending = analyze_income_vs_spending(txns)
        return InsightsResult(
            user_id=categorized.user_id,
            monthly_trend=monthly,
            category_changes=changes,
            recurring_payments=recurring,
            anomalies=anomalies,
            income_vs_spending=income_vs_spending,
            insights=generate_insights(
                categorized.category_spending, monthly, changes, recurring, anomalies, income_vs_spending
            ),
        )
