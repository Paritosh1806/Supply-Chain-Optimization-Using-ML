"""
STAGE 6 - MODEL EVALUATION AND COMPARISON
Chronological evaluation:
  Train: dates before 2016-01-01 (models are already trained)
  Validation: 2016 calendar year (model selection)
  Test: 2017 calendar year (final, held-out evaluation)

Run from the project root:
    python stage6_evaluation.py
"""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "processed_data" / "processed_supply_chain_data.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "stage6_7_outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "store", "item", "year", "month", "day", "day_of_week",
    "day_of_year", "week_of_year", "is_weekend", "lag_1", "lag_7",
    "lag_30", "rolling_mean_7", "rolling_mean_14", "rolling_mean_30"
]
TARGET = "sales"

def score(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred))
    }

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Processed dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    missing = [c for c in FEATURES + [TARGET, "date"] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    validation = df[(df.date >= "2016-01-01") & (df.date < "2017-01-01")].copy()
    test = df[(df.date >= "2017-01-01") & (df.date < "2018-01-01")].copy()
    if validation.empty or test.empty:
        raise ValueError("Expected validation data for 2016 and test data for 2017.")

    model_paths = {
        "Random Forest": MODEL_DIR / "random_forest_model.pkl",
        "XGBoost": MODEL_DIR / "xgboost_model.pkl",
    }
    models = {}
    for label, path in model_paths.items():
        if path.exists():
            try:
                models[label] = joblib.load(path)
            except Exception as exc:
                warnings.warn(f"Could not load {label} model ({path}): {exc}")

    if not models:
        raise FileNotFoundError(
            f"No readable trained model found in {MODEL_DIR}. "
            "Install requirements.txt and ensure the model .pkl files are present."
        )

    rows = []
    prediction_frames = {}
    for split_name, frame in [("Validation_2016", validation), ("Test_2017", test)]:
        X = frame[FEATURES]
        y = frame[TARGET]
        for label, model in models.items():
            pred = np.asarray(model.predict(X), dtype=float)
            pred = np.clip(pred, 0, None)
            metrics = score(y, pred)
            rows.append({"Split": split_name, "Model": label, **metrics})
            if split_name == "Test_2017":
                prediction_frames[label] = pd.DataFrame({
                    "date": frame["date"].to_numpy(),
                    "store": frame["store"].to_numpy(),
                    "item": frame["item"].to_numpy(),
                    "actual_sales": y.to_numpy(),
                    "predicted_sales": pred,
                    "absolute_error": np.abs(y.to_numpy() - pred)
                })

        # Simple seasonal-naive baseline: same item/store sales from 7 days earlier.
        baseline = np.clip(frame["lag_7"].to_numpy(dtype=float), 0, None)
        rows.append({"Split": split_name, "Model": "Seasonal Naive (lag_7)",
                     **score(y, baseline)})

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "model_evaluation.csv", index=False)
    if prediction_frames:
        pd.concat(prediction_frames.values(), keys=prediction_frames.keys(),
                  names=["model", "row"]).reset_index(level=0).rename(
                      columns={"level_0": "model"}
                  ).to_csv(OUTPUT_DIR / "test_predictions_2017.csv", index=False)

    # Feature importance is explanatory, not a substitute for test performance.
    importance_rows = []
    for label, model in models.items():
        try:
            reg = model.named_steps["regressor"]
            pre = model.named_steps["preprocessor"]
            names = pre.get_feature_names_out()
            values = reg.feature_importances_
            for name, value in zip(names, values):
                importance_rows.append({"Model": label, "Feature": name,
                                        "Importance": float(value)})
        except Exception as exc:
            warnings.warn(f"Feature importance unavailable for {label}: {exc}")
    if importance_rows:
        pd.DataFrame(importance_rows).sort_values(
            ["Model", "Importance"], ascending=[True, False]
        ).to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    # Validation MAE chooses the candidate. Test is reported separately and is not used to tune.
    val = results[results["Split"] == "Validation_2016"].sort_values("MAE")
    winner = val.iloc[0]["Model"]
    summary = {
        "validation_period": "2016-01-01 to 2016-12-31",
        "test_period": "2017-01-01 to 2017-12-31",
        "validation_mae_selected_model": str(winner),
        "models_evaluated": list(models.keys()),
        "warning": "Use validation results for model selection; report 2017 test results once as final generalization estimate."
    }
    (OUTPUT_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nSTAGE 6 - EVALUATION COMPLETE")
    print(results.to_string(index=False))
    print(f"\nValidation MAE leader: {winner}")
    print(f"Reports saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
