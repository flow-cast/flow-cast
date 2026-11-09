# Workflow

```
raw data → validate → clean → Stage 1 categorize → Stage 2 insights → Stage 3 forecast → Stage 4 risk → API → frontend
```

**Training** (`scripts/train_forecasting_model.py`): load → validate → clean → features → chronological split →
evaluate baselines → train candidates → evaluate → refit selected model on all history → save to `artifacts/`.

**Inference** (`scripts/run_pipeline.py`, API): `InferencePipeline` loads and cleans data once, then for a user:
Stage 1 → Stage 2 → Stage 3 (loads `artifacts/models/forecasting_model.joblib`; falls back to the baseline and
reports it in `model_used` if no model exists) → Stage 4.

`WorkflowContext` carries `transactions`, `categorized`, `insights`, `forecast` (including projected balance) and
`risk` between stages so nothing is recomputed.
