# Frontend integration

The frontend only requests JSON from `/api/v1/` and renders it: summary, category chart, insights, forecast chart,
projected balance vs reserve line, risk status, explanation, recommendations. It must not recompute forecast or risk.
Start with `GET /overview/{user_id}`; fetch `/forecast/{user_id}` for the chart series. Set CORS origins with `FLOW_CAST_CORS_ORIGINS`.
