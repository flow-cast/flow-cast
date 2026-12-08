"""FLOW_Cast Streamlit dashboard.

Run from the project root:  streamlit run frontend/app.py

The app calls the Python pipeline directly (no API server needed) and only renders
its results.
"""
import re
import sys
from html import escape
from pathlib import Path

# Hosts such as Streamlit Community Cloud do not install the package, so add src/ here,
# before anything that imports flow_cast.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import charts  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import view_model as vm  # noqa: E402

from flow_cast.common.exceptions import FlowCastError  # noqa: E402
from flow_cast.common.paths import load_config, project_path  # noqa: E402
from flow_cast.pipeline.inference_pipeline import InferencePipeline  # noqa: E402
from flow_cast.pipeline.upload_pipeline import UploadOptions, run_upload  # noqa: E402

SAMPLE, UPLOAD = "Sample users", "Upload CSV"
EXAMPLE_CSV = "data/sample/new_user_bank_export.csv"


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading data and model…")
def get_pipeline() -> InferencePipeline:
    return InferencePipeline()


@st.cache_resource(show_spinner="Running the four stages…", max_entries=64)
def get_context(user_id: str):
    return get_pipeline().run(user_id)


def md(text) -> str:
    """Escape text for st.markdown: `$` would start LaTeX, and merchant names are user input."""
    return re.sub(r"([\\`*_\[\]<>#$~|:])", r"\\\1", str(text))


def block(css_class: str, inner: str) -> None:
    """Custom HTML styled by style.css. Callers must escape any text they put in `inner`."""
    st.html(f'<div class="fc {css_class}">{inner}</div>')


# ---------------------------------------------------------------- sidebar
def step_user(ids: list[str], step: int) -> None:
    st.session_state.user = ids[(ids.index(st.session_state.user) + step) % len(ids)]


def sample_controls() -> str:
    ids = get_pipeline().user_ids()
    st.selectbox("Select user", ids, key="user")
    left, right = st.columns(2)
    left.button("‹ Previous", on_click=step_user, args=(ids, -1), width="stretch")
    right.button("Next ›", on_click=step_user, args=(ids, 1), width="stretch")
    return st.session_state.user


def upload_controls() -> None:
    file = st.file_uploader("Transactions CSV", type="csv",
                            help="Columns: date, description, amount, balance. At least 120 days.")
    use_example = st.button("Use the example file", width="stretch")

    st.markdown("**Other parameters (optional)**")
    current = st.number_input("Current balance ($)", value=None, placeholder="Last balance in file",
                              help="Required if the file has no balance column.")
    reserve = st.number_input("Minimum reserve ($)", min_value=0.0, value=None,
                              placeholder=f"{load_config('risk_config')['default_minimum_reserve']:,.0f}")
    income = st.number_input("Monthly income ($)", min_value=0.0, value=None,
                             placeholder="Average from file")
    rent = st.number_input("Monthly rent ($)", min_value=0.0, value=None,
                           placeholder="Average from file")
    horizon = load_config("model_config")["forecast"]["horizon_days"]
    days = st.number_input("Forecast days", min_value=1, max_value=horizon, value=horizon, step=1)
    run = st.button("Run forecast", type="primary", width="stretch")

    if not (run or use_example):
        return
    if use_example:
        path = project_path(EXAMPLE_CSV)
        content, name = path.read_bytes(), path.name
    elif file is not None:
        content, name = file.getvalue(), file.name
    else:
        st.error("Choose a CSV file first, or use the example file.")
        return

    options = UploadOptions(
        current_balance=current, minimum_reserve=reserve, monthly_income=income,
        monthly_rent=rent, forecast_days=int(days))
    st.session_state.pop("upload", None)   # never show old results beside a new error
    try:
        with st.spinner("Running the four stages…"):
            result = run_upload(content, options, get_pipeline().stages, filename=name)
    except FlowCastError as exc:
        # the pipeline asks for a user_id here, which the app does not collect
        st.error("The file holds more than one person. Upload one person's transactions."
                 if "pass user_id" in str(exc) else md(exc))
    else:
        st.session_state.upload = (name, result)


def profile_panel(ctx) -> None:
    period = ctx.categorized.period
    rows = {
        "Analysis period": f"{vm.day(period['start'])} to {vm.day(period['end'])}",
        "Transactions": f"{ctx.categorized.summary['transaction_count']:,}",
        "Minimum reserve": vm.money(ctx.risk.required_reserve),
        "Forecast model": vm.model_label(ctx.forecast.model_used),
    }
    block("fc-rows", "".join(f"<div><span>{escape(k)}</span><span>{escape(v)}</span></div>"
                             for k, v in rows.items()))
    block("fc-nav", "".join(f'<a href="#{anchor}">{name}</a>' for anchor, name in (
        ("categorization", "Categorization"), ("insights", "Insights"),
        ("forecast", "Cashflow forecast"), ("risk", "Risk status"))))


# ---------------------------------------------------------------- main page
def overview(ctx, who: str) -> None:
    risk, fc = ctx.risk, ctx.forecast.summary
    st.html(f'<div class="fc"><span class="fc-badge fc-{escape(risk.status)}">'
            f"{escape(risk.status)} risk, score {risk.score}</span></div>")
    st.title(md(vm.headline(ctx, who)), anchor=False)
    st.markdown(md(
        f"Balance on {vm.day(ctx.categorized.period['end'])} is {vm.money(fc['current_balance'])}. "
        f"The forecast bottoms out at {vm.money(risk.minimum_projected_balance)} on "
        f"{vm.day(risk.minimum_balance_date)} and ends at "
        f"{vm.money(fc['ending_projected_balance'])}. "
        f"Model: {vm.model_label(ctx.forecast.model_used)}."))
    if ctx.forecast.model_used.startswith("baseline"):
        st.warning("The trained model is not available, so a baseline forecast is shown. "
                   "Run `make train` to create the model.")

    metrics = [
        ("Current balance", vm.money(fc["current_balance"])),
        ("Expected inflow", vm.money(fc["total_inflow"])),
        ("Expected outflow", vm.money(fc["total_outflow"])),
        ("Net cashflow", vm.money(fc["net_cashflow"])),
        ("Projected balance", vm.money(fc["ending_projected_balance"])),
        ("Minimum reserve", vm.money(risk.required_reserve)),
    ]
    low = {"Current balance": fc["current_balance"] < 0, "Net cashflow": fc["net_cashflow"] < 0,
           "Projected balance": fc["ending_projected_balance"] < risk.required_reserve}
    block("fc-kpis", "".join(
        f'<div><small>{label}</small><span class="{"neg" if low.get(label) else ""}">'
        f"{escape(value)}</span></div>" for label, value in metrics))

    st.altair_chart(charts.balance_chart(vm.balance_path(ctx), risk.required_reserve),
                    width="stretch")
    stage_strip(ctx)


def stage_strip(ctx) -> None:
    """One card per stage with its main answer, linking to the section below."""
    top = ctx.categorized.top_category or {"name": "No category", "percentage": 0}
    net = ctx.forecast.summary["net_cashflow"]
    days = ctx.forecast.summary["horizon_days"]
    cards = [
        ("Where is the money going?", "Categorization", "categorization",
         f"{top['name']} leads, {top['percentage']}%"),
        ("What stands out?", "Insights", "insights",
         f"{len(ctx.insights.insights)} ranked findings"),
        (f"What happens in the next {days} days?", "Cashflow forecast", "forecast",
         f"Net {'+' if net > 0 else ''}{vm.money(net)}"),
        ("Is the reserve safe?", "Risk status", "risk",
         f"{ctx.risk.status}, {ctx.risk.score}"),
    ]
    block("fc-flow", "".join(
        f'<a href="#{anchor}"><small>{escape(question)}</small><strong>{name}</strong>'
        f"<em>{escape(answer)}</em></a>" for question, name, anchor, answer in cards))


def categorization(ctx) -> None:
    result = ctx.categorized
    top = result.top_category or {"name": "No category", "percentage": 0}
    st.header(md(f"{top['name']} takes {top['percentage']}% of spending"), anchor="categorization")
    st.caption(f"Stage 1 groups {result.summary['transaction_count']:,} completed transactions "
               "into categories and totals each one.")
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Spending by category", anchor=False)
        st.altair_chart(charts.category_chart(result.category_spending), width="stretch")
    with right:
        st.subheader("Totals for the analysis period", anchor=False)
        summary, ratios = result.summary, ctx.insights.income_vs_spending
        ratio, savings = ratios["spending_to_income_ratio"], ratios["savings_rate"]
        rows = [(label, vm.money(summary[key])) for label, key in (
            ("Income", "total_income"), ("Spending", "total_spending"),
            ("Refunds", "total_refunds"), ("Transfers", "total_transfers"),
            ("Net cashflow", "net_cashflow"))]
        rows += [("Spending to income", "n/a" if ratio is None else f"{ratio:.2f}×"),
                 ("Savings rate", "n/a" if savings is None else f"{savings:.1%}")]
        pressure = ctx.insights.reserve_pressure
        if pressure:
            rows.append(("Days at or below reserve",
                         f"{pressure['days_at_or_below']} of {pressure['days']}"))
        table(rows, ["Measure", "Value"])


def table(rows, columns, empty: str = "None") -> None:
    if len(rows) == 0:
        st.caption(empty)
        return
    cells = [[md(value) for value in row] for row in rows]   # st.table renders markdown
    st.table(pd.DataFrame(cells, columns=columns), hide_index=True, border="horizontal")


def insights(ctx) -> None:
    result = ctx.insights
    cards = result.cards[:load_config("insights_config")["ranking"]["top_n"]]
    alerts = sum(c.severity == "alert" for c in cards)
    title = (f"{alerts} alert{'s' if alerts > 1 else ''} among the top {len(cards)} findings"
             if alerts else f"No alerts in the top {len(cards)} findings")
    st.header(title, anchor="insights")
    st.caption("Stage 2 looks for trends, recurring bills, unusual payments and pressure on the "
               "reserve, then ranks what matters most.")
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Top insights", anchor=False)
        items = []
        for card in cards:
            label = vm.INSIGHT_LABELS.get(card.type, card.type.replace("_", " ").title())
            items.append(f'<div class="fc-card fc-{escape(card.severity)}"><b>{escape(label)}</b>'
                         f"<span>{escape(card.headline)}</span></div>")
        block("fc-cards", "".join(items))
    with right:
        st.subheader("Income and spending, last 12 months", anchor=False)
        st.altair_chart(charts.monthly_chart(result.monthly_trend), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Recurring payments detected", anchor=False)
        table([(r.merchant, r.cadence, vm.money(r.avg_amount, 2), vm.money(r.monthly_amount, 2))
               for r in result.recurring_payments.head(8).itertuples()],
              ["Merchant", "Cadence", "Typical", "Per month"], "None detected")
    with right:
        st.subheader("Unusual payments (robust z-score)", anchor=False)
        table([(vm.day(a.transaction_date), a.merchant, vm.money(a.amount, 2),
                f"{a.ratio_to_usual}× {vm.money(a.median)}")
               for a in result.anomalies.head(4).itertuples()],
              ["Date", "Merchant", "Amount", "vs usual"], "None flagged")


def forecast(ctx) -> None:
    fc = ctx.forecast.summary
    kind = "surplus" if fc["net_cashflow"] >= 0 else "shortfall"
    st.header(md(f"Expected {kind} of {vm.money(abs(fc['net_cashflow']))} over "
                 f"{fc['horizon_days']} days"), anchor="forecast")
    st.caption("Stage 3 adds scheduled income and bills to a prediction of variable spending, "
               "then rolls the balance forward day by day.")
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Forecast net cashflow per day", anchor=False)
        st.altair_chart(charts.net_cashflow_chart(ctx.forecast.daily), width="stretch")
    with right:
        st.subheader("Forecast summary", anchor=False)
        table([
            ("Starting balance", vm.money(fc["current_balance"])),
            ("Expected inflow", vm.money(fc["total_inflow"])),
            ("Expected outflow", vm.money(fc["total_outflow"])),
            ("Scheduled bills in window", vm.money(fc["expected_outflow"])),
            ("Net cashflow", vm.money(fc["net_cashflow"])),
            ("Lowest projected balance", " on ".join((
                vm.money(fc["minimum_projected_balance"]), vm.day(fc["minimum_balance_date"])))),
            ("Ending projected balance", vm.money(fc["ending_projected_balance"])),
        ], ["Measure", "Value"])


def risk_status(ctx) -> None:
    risk, cfg = ctx.risk, load_config("risk_config")
    st.header(md(vm.risk_headline(ctx)), anchor="risk")
    st.caption("Stage 4 checks the whole projected path against the reserve and scores depth, "
               "duration, proximity and volatility.")
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader(f"Risk score: {risk.score}", anchor=False)
        st.altair_chart(charts.score_gauge(risk.score, cfg["status_thresholds"]), width="stretch")
        st.subheader("What drives the score", anchor=False)
        block("", "".join(
            f'<div class="fc-bar"><span>{escape(name.title())}</span>'
            f'<i><i style="width:{min(max(part.value, 0.0), 1.0):.1%}"></i></i>'
            f"<span>{part.contribution} / {part.weight * 100:.0f}</span></div>"
            for name, part in risk.components.items()))
        st.caption("Weights come from configs/risk_config.yaml.")
    with right:
        st.subheader("Explanation", anchor=False)
        st.markdown(md(risk.explanation))
        st.subheader("Suggested next steps", anchor=False)
        st.markdown("\n".join(f"{n}. {md(text)}"
                              for n, text in enumerate(risk.recommendations, 1)))


def upload_details(name: str, result) -> None:
    report, used = result.report, result.profile_used
    st.header(md(f"Results for {name}"), anchor=False)
    st.markdown(md(
        f"{report.rows_used:,} of {report.rows_received:,} rows used, covering "
        f"{report.history_days} days from {vm.day(report.start_date)} to "
        f"{vm.day(report.end_date)}. Monthly income {vm.money(used['monthly_income'])}, rent "
        f"{vm.money(used['monthly_rent'])}, reserve {vm.money(used['minimum_reserve'])}."))
    for warning in report.warnings:
        st.warning(md(warning))
    left, right = st.columns(2)
    with left:
        st.subheader("Recurring pay and rent used as scheduled", anchor=False)
        table([(i["description"], i["cadence"], vm.money(i["typical_amount"], 2),
                vm.day(i["next_expected_date"])) for i in result.schedule_detected],
              ["Item", "Cadence", "Typical", "Next"], "None found")
    with right:
        st.subheader("Assumptions", anchor=False)
        notes = [f"{count} rows dropped: {why}" for why, count in report.rows_dropped.items()]
        notes += result.assumptions + report.inferred
        st.markdown("\n".join(f"- {md(n)}" for n in notes) or "None")
    if result.backtest:
        accuracy(result.backtest)


def accuracy(test: dict) -> None:
    st.subheader("Accuracy check on past days", anchor=False)
    if not test["ran"]:
        st.caption(md(f"Not run: {test['reason']}."))
        return
    verb = {True: "beat", False: "did not beat"}
    st.markdown(md(
        f"The last {test['horizon_days']} days were hidden and forecast from earlier data. The "
        f"model {verb[test['beats_schedule_only']]} the schedule-only baseline and "
        f"{verb[test['beats_average_last_30_days']]} the 30-day average. Predicted ending balance "
        f"{vm.money(test['balance']['predicted_ending'])}, actual "
        f"{vm.money(test['balance']['actual_ending'])}."))
    names = {"model": "Random Forest", "schedule_only": "Schedule only",
             "average_last_30_days": "Average of last 30 days"}
    table([(names.get(k, k), vm.money(m["mae"], 2), vm.money(m["rmse"], 2),
            vm.money(m["total_error"])) for k, m in test["daily_net_cashflow"].items()],
          ["Method", "Daily error (MAE)", "RMSE", "Total error"])


def upload_help() -> None:
    st.title("Forecast your own transactions", anchor=False)
    st.markdown("Choose a CSV in the sidebar, set any parameters you know, then press "
                "**Run forecast**. The trained model is used as it is; nothing is retrained or "
                "saved to disk.")
    st.subheader("File format", anchor=False)
    table([("date", "Transaction date", "2026-03-14"),
           ("description", "Merchant or bank text", "OAKWOOD APTS RENT"),
           ("amount", "Negative is money out", "-1325.00"),
           ("balance", "Balance after the transaction", "2860.40")],
          ["Column", "What it holds", "Example"])


def main() -> None:
    st.set_page_config(page_title="FLOW_Cast", page_icon=":material/monitoring:", layout="wide")
    st.html(Path(__file__).with_name("style.css"))
    ctx, who, uploaded = None, None, None
    with st.sidebar:
        block("", '<div class="fc-brand"><b>FLOW</b>_Cast</div>'
                  '<div class="fc-sub">Financial analysis and cashflow forecasting</div>')
        mode = st.radio("Data source", [SAMPLE, UPLOAD], key="mode", horizontal=True,
                        label_visibility="collapsed")
        if mode == SAMPLE:
            who = sample_controls()
            try:
                ctx = get_context(who)
            except FlowCastError as exc:
                st.error(md(exc))
        else:
            upload_controls()
            uploaded = st.session_state.get("upload")
            if uploaded:
                ctx, who = uploaded[1].context, "Your account"
        if ctx is not None:
            profile_panel(ctx)

    if ctx is None:
        if mode == UPLOAD:
            upload_help()
        return

    overview(ctx, who)
    if uploaded:
        st.divider()
        upload_details(*uploaded)
    for section in (categorization, insights, forecast, risk_status):
        st.divider()
        section(ctx)
    st.divider()
    st.caption("Prototype. Sample users are synthetic, not real people or accounts. The model was "
               "trained on synthetic data, so treat forecasts as a demonstration, not financial "
               "advice.")


main()
