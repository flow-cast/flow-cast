import pandas as pd


def analyze_income_vs_spending(df: pd.DataFrame) -> dict:
    inc = df.loc[df["flow_class"] == "income", "amount"].sum()
    spend = df.loc[df["flow_class"] == "expense", "amount"].sum()
    refunds = df.loc[df["flow_class"] == "refund", "amount"].sum()
    net = inc + refunds - spend
    return {
        "income": round(float(inc), 2),
        "spending": round(float(spend), 2),
        "net_cashflow": round(float(net), 2),
        "savings_rate": round(float(net / inc), 4) if inc > 0 else 0.0,
        "spending_to_income_ratio": round(float(spend / inc), 4) if inc > 0 else 0.0,
    }
