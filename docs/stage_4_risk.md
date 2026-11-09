# Stage 4 — Risk status

Evaluates the **whole projected balance path**, not the ending balance: a dip below reserve on day 10 counts even if the
balance recovers by day 30.

`score (0–100) = 100 × (w_shortfall·depth + w_duration·days_below/horizon + w_proximity·closeness + w_volatility·σ/reserve)`,
each term clipped to [0,1]. Weights, status thresholds (LOW/MEDIUM/HIGH/CRITICAL) and the "negative balance ⇒ at least
CRITICAL" rule are all in `configs/risk_config.yaml`. The reserve is `minimum_reserve` from the user profile.

Explanations and recommendations are generated from computed values (shortfall, first breach date, next scheduled bill,
whether the dip recovers) — never fixed text unrelated to the numbers.
