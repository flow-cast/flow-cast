# ML modelling notes

- Problem: direct 30-day-ahead regression of variable daily net cashflow per user, pooled across users.
- Features: calendar, scheduled income/bills for the day, lagged rolling mean/std (30, 90) of variable net and expenses,
  lag-30 value, lagged weekday mean, user profile income/rent. `user_id` and all label columns are excluded.
- Pipeline artifact: sklearn `Pipeline` (median imputer [+ scaler] + model). Fitted preprocessing steps are also saved
  to `artifacts/preprocessors/feature_pipeline.joblib`; the final model is refit on all labelled history.
- Evaluation: MAE, RMSE, directional accuracy, and error of the whole-window cumulative net, on the same rows for baselines and models.
- Caveat: data are synthetic; results say nothing about real-world accuracy.
