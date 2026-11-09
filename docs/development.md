# Development rules

1. Keep the four stages separate. 2. No business logic in `api/`. 3. No hard-coded config — use `configs/`.
4. Never modify `data/raw/`. 5. No future leakage. 6. Chronological splits only. 7. Baseline before advanced model.
8. Avoid double counting (transfers, refunds, scheduled flows). 9. Risk uses the whole projected path.
10. Notebooks are experimental; move final logic into `src/flow_cast/`.

Branches: `main`, `develop`, `feature/*`. Commits: `feat:`, `fix:`, `refactor:`, `docs:`.
There is intentionally no `tests/` directory in this project; `scripts/run_pipeline.py` and the CI smoke workflow are the end-to-end checks.
