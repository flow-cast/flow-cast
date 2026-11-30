# ML modelling notes

Stage 3 forecasting is documented in `stage_3_forecasting.md` (design, leakage rules, baselines, results,
limitations) and in `notebooks/stage_3_forecasting/stage3_forecasting.ipynb`. In short: one pooled
`HistGradientBoostingRegressor` predicts variable daily net cashflow at least 30 days ahead; MAE and RMSE are the
primary metrics. The data are synthetic, so results say nothing about real-world accuracy.
