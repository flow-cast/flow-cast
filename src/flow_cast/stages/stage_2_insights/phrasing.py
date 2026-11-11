"""Plain-English wording for insights.

Numbers are computed elsewhere; this module only chooses a sentence shape. Each insight
key has several phrasings. The choice is seeded by (user_id, key, seed) — by default the
seed is today's date — so text is stable within a day, changes from day to day, and is
fully reproducible in tests by passing an explicit seed.

Rules followed by every template: dollars first and % second, whole dollars, "about" for
estimates, name the comparison basis, "unusual" not "fraud", history in past tense.
"""
import hashlib
from datetime import date

VARIANTS: dict[str, list[str]] = {
    "top_category": [
        "{category} is your biggest expense: {amount}, {share} of everything you spent.",
        "You spent the most on {category}: {amount}, or {share} of your spending.",
        "{category} took the largest share of your spending at {amount} ({share}).",
        "Most of your money went to {category}: {amount}, {share} of the total.",
    ],
    # Used when the top category is a fixed cost such as rent: that is not a discovery,
    # so lead with the biggest flexible category instead.
    "top_flexible_category": [
        "Apart from fixed costs like {fixed}, {category} is your biggest expense: {amount}, {share} of everything you spent.",
        "After fixed bills such as {fixed}, you spent the most on {category}: {amount} ({share}).",
        "Leaving aside fixed costs like {fixed}, {category} took the largest share at {amount} ({share}).",
    ],
    "category_up": [
        "You spent {delta} more on {category} in {m2} than in {m1} ({pct}).",
        "{category} cost you {delta} more in {m2} than in {m1} ({pct}).",
        "Compared with {m1}, you spent {delta} extra on {category} in {m2} ({pct}).",
        "{category} went up by {delta} from {m1} to {m2} ({pct}).",
    ],
    "category_down": [
        "You spent {delta} less on {category} in {m2} than in {m1} ({pct}).",
        "{category} cost you {delta} less in {m2} than in {m1} ({pct}).",
        "Compared with {m1}, you spent {delta} less on {category} in {m2} ({pct}).",
        "{category} came down by {delta} from {m1} to {m2} ({pct}).",
    ],
    "category_new": [
        "{category} was new in {m2}: you spent {amount}, compared with nothing in {m1}.",
        "You spent {amount} on {category} in {m2}, after nothing in {m1}.",
        "In {m2} you started spending on {category}: {amount}, up from $0 in {m1}.",
    ],
    "recurring": [
        "You have {count} regular payments totalling about {monthly} a month, {share} of your spending.",
        "About {monthly} a month goes to {count} regular payments, {share} of what you spend.",
        "{count} regular payments add up to about {monthly} a month ({share} of your spending).",
        "Your {count} recurring payments cost about {monthly} a month, {share} of your spending.",
    ],
    "anomaly": [
        "On {date} you paid {amount} at {merchant}, about {ratio}x your usual {usual} for {category}.",
        "A {amount} payment at {merchant} on {date} was unusually large, about {ratio}x your usual {usual} for {category}.",
        "{merchant} charged you {amount} on {date}, about {ratio}x what you usually spend on {category} ({usual}).",
    ],
    "overspend": [
        "You earned {income} and spent {spending}, about {pct} more than you earned.",
        "Your spending of {spending} was about {pct} more than your income of {income}.",
        "You spent {spending} against {income} of income, about {pct} more than you earned.",
        "Spending ({spending}) was about {pct} higher than income ({income}).",
    ],
    "saved": [
        "You earned {income} and spent {spending}, keeping about {pct} of your income.",
        "Your income of {income} covered your spending of {spending}, leaving about {pct} unspent.",
        "You spent {spending} out of {income} earned, saving about {pct}.",
    ],
    "no_income": [
        "No income was recorded in this period, while you spent {spending}.",
        "You spent {spending} in this period with no income recorded.",
    ],
    "reserve_below": [
        "Your balance was at or below your {reserve} cushion on {days_below} of {days} days ({pct}).",
        "On {days_below} of {days} days ({pct}) your balance was at or under your {reserve} cushion.",
        "Your balance dipped to or below the {reserve} cushion on {days_below} of {days} days ({pct}).",
    ],
    "reserve_ok": [
        "Your balance stayed above your {reserve} cushion on all {days} days.",
        "You kept more than your {reserve} cushion every day for {days} days.",
    ],
    "window_up": [
        "You spent {delta} more in the last {n} days than in the {n} days before ({pct}).",
        "Your spending in the last {n} days was {delta} higher than in the previous {n} days ({pct}).",
        "Compared with the {n} days before, you spent {delta} more in the last {n} days ({pct}).",
    ],
    "window_down": [
        "You spent {delta} less in the last {n} days than in the {n} days before ({pct}).",
        "Your spending in the last {n} days was {delta} lower than in the previous {n} days ({pct}).",
        "Compared with the {n} days before, you spent {delta} less in the last {n} days ({pct}).",
    ],
}


def money(value: float) -> str:
    """Whole dollars: 1041.6 -> '$1,042'."""
    return f"${abs(value):,.0f}"


def money_cents(value: float) -> str:
    """Exact amounts for single transactions: '$491.96'."""
    return f"${abs(value):,.2f}"


def percent(fraction: float) -> str:
    """0.234 -> '23%'."""
    return f"{abs(fraction) * 100:.0f}%"


def signed_percent(pct: float) -> str:
    """57.2 -> '+57%', -12.4 -> '-12%'."""
    return f"{pct:+.0f}%"


class Phraser:
    """Picks a phrasing per insight and never repeats a phrasing on the same screen."""

    def __init__(self, user_id: str, seed: str | int | None = None):
        self.user_id = user_id
        self.seed = str(seed) if seed is not None else date.today().isoformat()
        self._used: dict[str, set[int]] = {}

    def _start_index(self, key: str, n: int) -> int:
        # hashlib (not hash()) so the choice is identical across Python processes.
        digest = hashlib.sha256(f"{self.user_id}|{key}|{self.seed}".encode()).hexdigest()
        return int(digest, 16) % n

    def render(self, key: str, **facts) -> str:
        variants = VARIANTS[key]
        used = self._used.setdefault(key, set())
        start = self._start_index(key, len(variants))
        # Walk from the seeded start to the first phrasing not used yet on this screen.
        order = [(start + i) % len(variants) for i in range(len(variants))]
        index = next((i for i in order if i not in used), start)
        used.add(index)
        return variants[index].format(**facts)
