"""Altair charts for the dashboard."""
import altair as alt
import pandas as pd

TEAL, BRICK, AMBER, ORANGE, SLATE = "#0b5d63", "#b3261e", "#a35f00", "#c2410c", "#7f8c8d"
STATUS_COLORS = {"LOW": TEAL, "MEDIUM": AMBER, "HIGH": ORANGE, "CRITICAL": BRICK}
DOLLARS = "$,.0f"


def balance_chart(path: pd.DataFrame, reserve: float) -> alt.LayerChart:
    lines = alt.Chart(path).mark_line(strokeWidth=2.5).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("balance:Q", title=None, axis=alt.Axis(format=DOLLARS)),
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=["Actual", "Forecast"], range=[SLATE, TEAL])),
        tooltip=[alt.Tooltip("date:T", title="Date"),
                 alt.Tooltip("balance:Q", title="Balance", format="$,.2f"),
                 alt.Tooltip("series:N", title="Series")],
    )
    level = pd.DataFrame({"reserve": [reserve], "label": [f"Reserve ${reserve:,.0f}"]})
    rule = alt.Chart(level).mark_rule(color=BRICK, strokeDash=[6, 4]).encode(y="reserve:Q")
    label = alt.Chart(level).mark_text(color=BRICK, align="left", dx=4, dy=-7).encode(
        x=alt.value(0), y="reserve:Q", text="label:N")
    low = path[path["series"] == "Forecast"].nsmallest(1, "balance")
    point = alt.Chart(low).mark_point(size=90, filled=True, color=TEAL).encode(
        x="date:T", y="balance:Q",
        tooltip=[alt.Tooltip("date:T", title="Lowest on"),
                 alt.Tooltip("balance:Q", title="Balance", format="$,.2f")])
    return alt.layer(lines, rule, label, point).properties(height=340)


def category_chart(categories: pd.DataFrame) -> alt.Chart:
    return alt.Chart(categories).mark_bar(color=TEAL).encode(
        x=alt.X("total:Q", title=None, axis=alt.Axis(format=DOLLARS)),
        y=alt.Y("category:N", sort="-x", title=None, axis=alt.Axis(labelLimit=160)),
        tooltip=[alt.Tooltip("category:N", title="Category"),
                 alt.Tooltip("total:Q", title="Spent", format="$,.2f"),
                 alt.Tooltip("percentage:Q", title="Share %"),
                 alt.Tooltip("transaction_count:Q", title="Payments")],
    ).properties(height=max(240, 24 * len(categories)))


def monthly_chart(monthly: pd.DataFrame) -> alt.Chart:
    long = monthly.tail(12).melt("year_month", ["income", "spending"], "kind", "amount")
    long["kind"] = long["kind"].str.title()
    return alt.Chart(long).mark_bar().encode(
        x=alt.X("year_month:O", title=None, axis=alt.Axis(labelAngle=-45)),
        xOffset="kind:N",
        y=alt.Y("amount:Q", title=None, axis=alt.Axis(format=DOLLARS)),
        color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=["Income", "Spending"], range=[TEAL, SLATE])),
        tooltip=[alt.Tooltip("year_month:O", title="Month"), alt.Tooltip("kind:N", title="Type"),
                 alt.Tooltip("amount:Q", title="Amount", format="$,.2f")],
    ).properties(height=300)


def net_cashflow_chart(daily: pd.DataFrame) -> alt.Chart:
    return alt.Chart(daily[["date", "forecasted_net_cashflow"]]).mark_bar().encode(
        x=alt.X("yearmonthdate(date):O", title=None,
                axis=alt.Axis(format="%d %b", labelAngle=-45, labelOverlap=True)),
        y=alt.Y("forecasted_net_cashflow:Q", title=None, axis=alt.Axis(format=DOLLARS)),
        color=alt.condition(alt.datum.forecasted_net_cashflow >= 0,
                            alt.value(TEAL), alt.value(BRICK)),
        tooltip=[alt.Tooltip("yearmonthdate(date):O", title="Date", format="%d %b %Y"),
                 alt.Tooltip("forecasted_net_cashflow:Q", title="Net", format="$,.2f")],
    ).properties(height=300)


def score_gauge(score: float, thresholds: dict) -> alt.LayerChart:
    """0-100 bar split at the configured status thresholds, with the score marked."""
    names = sorted(thresholds, key=thresholds.get)
    starts = [thresholds[n] for n in names]
    zones = pd.DataFrame({"status": names, "start": starts, "end": starts[1:] + [100]})
    zones["middle"] = (zones["start"] + zones["end"]) / 2
    zones["label"] = [f"{n} {a}-{b}" for n, a, b in zip(names, zones["start"], zones["end"])]
    scale = alt.Scale(domain=[0, 100])
    bands = alt.Chart(zones).mark_bar(height=18).encode(
        y=alt.value(42),
        x=alt.X("start:Q", scale=scale, title=None, axis=None),
        x2="end:Q",
        color=alt.Color("status:N", legend=None, scale=alt.Scale(
            domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values()))))
    labels = alt.Chart(zones).mark_text(color=SLATE).encode(
        y=alt.value(12), x=alt.X("middle:Q", scale=scale), text="label:N")
    marker = alt.Chart(pd.DataFrame({"score": [score]})).mark_tick(
        thickness=4, size=34, color="#222831").encode(
        y=alt.value(42), x=alt.X("score:Q", scale=scale), tooltip=[alt.Tooltip("score:Q", title="Risk score")])
    return alt.layer(bands, labels, marker).properties(height=64)
