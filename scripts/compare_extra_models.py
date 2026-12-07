"""Experiment: tree ensembles (Random Forest, XGBoost, histogram boosting) and Ridge.

Standalone: it reuses the Stage 3 features, splits and metrics, and does not change the
saved model, config or reports. Settings are chosen on the validation window (last 90
days of training) by MAE; only the chosen setting of each family is scored on test.

Needs xgboost (`pip install xgboost`). Run: python scripts/compare_extra_models.py
"""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from xgboost import XGBRegressor

from flow_cast.common.paths import load_config, project_path
from flow_cast.common.utils import save_json
from flow_cast.data.loader import load_all
from flow_cast.data.splitter import chronological_split
from flow_cast.preprocessing.pipeline import preprocess_datasets
from flow_cast.stages.stage_3_forecasting.baseline import REFERENCE
from flow_cast.stages.stage_3_forecasting.evaluation import evaluate_predictions, relative_score
from flow_cast.stages.stage_3_forecasting.forecast_features import feature_columns
from flow_cast.stages.stage_3_forecasting.model import build_model
from flow_cast.stages.stage_3_forecasting.target import TARGET
from flow_cast.stages.stage_3_forecasting.train import (
    prepare_training_frame,
    score_baselines,
    split_train_test,
)


def random_forest(**params):
    return RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1, **params)


def xgboost(**params):
    return XGBRegressor(objective="reg:squarederror", random_state=42, n_jobs=-1,
                        subsample=0.8, colsample_bytree=0.8, **params)


def hist_gradient_boosting():
    # The previously selected model, with the settings it was served with.
    return HistGradientBoostingRegressor(loss="squared_error", max_iter=200, learning_rate=0.05,
                                         max_depth=4, min_samples_leaf=20, random_state=42)


def main() -> None:
    config = load_config("model_config")
    columns = feature_columns(config)
    frame = prepare_training_frame(preprocess_datasets(load_all()), config)
    train, test = split_train_test(frame, config)
    fit, val = chronological_split(train, config["forecast"]["validation_days"])

    def score(model, fit_rows, eval_rows):
        model.fit(fit_rows[columns], fit_rows[TARGET])
        predicted = pd.Series(model.predict(eval_rows[columns]), index=eval_rows.index)
        return evaluate_predictions(eval_rows, eval_rows[TARGET], predicted)

    families = {
        "random_forest": (random_forest, [
            {"max_depth": depth, "min_samples_leaf": leaf, "max_features": features}
            for depth in (6, 10, None) for leaf in (5, 20, 50) for features in (0.5, 1.0)
        ]),
        "xgboost": (xgboost, [
            {"max_depth": depth, "n_estimators": trees, "learning_rate": rate}
            for depth in (2, 3, 4, 6) for trees, rate in ((200, 0.05), (500, 0.02), (400, 0.05))
        ]),
        # Fixed settings, for a side-by-side comparison.
        "hist_gradient_boosting": (hist_gradient_boosting, [{}]),
        "ridge": (lambda: build_model("ridge", config), [{}]),
    }

    reference_mae = score_baselines(test, config)[REFERENCE]["mae"]
    results = {}
    for name, (make, grid) in families.items():
        validation = [(score(make(**params), fit, val), params) for params in grid]
        best_val, best_params = min(validation, key=lambda item: item[0]["mae"])
        test_metrics = score(make(**best_params), train, test)
        test_metrics["relative_score"] = relative_score(test_metrics["mae"], reference_mae)
        results[name] = {"settings_tried": len(grid), "best_params": best_params,
                         "validation": best_val, "test": test_metrics}

    header = ("model", "val_mae", "val_rmse", "mae", "rmse", "r2", "median_ae", "bias", "score")
    print(("{:<24}" + "{:>10}" * 8).format(*header))
    for name, r in results.items():
        v, t = r["validation"], r["test"]
        print(("{:<24}" + "{:>10.2f}" * 8).format(
            name, v["mae"], v["rmse"], t["mae"], t["rmse"], t["r2"], t["median_ae"],
            t["mean_error"], t["relative_score"]))
    for name, r in results.items():
        print(f"{name}: tried {r['settings_tried']}, chose {r['best_params']}")

    save_json(results, project_path("reports/experiment_results") / "extra_models.json")


if __name__ == "__main__":
    main()
