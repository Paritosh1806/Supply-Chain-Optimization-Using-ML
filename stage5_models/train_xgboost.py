
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# STEP 1: SET PROJECT PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

# ==========================================
# STEP 2: LOAD PROCESSED DATASET
# ==========================================

df = pd.read_csv(
    BASE_DIR / "processed_data" /
    "processed_supply_chain_data.csv",
    parse_dates=["date"]
)

print("DATASET LOADED SUCCESSFULLY!")
print("Dataset shape:", df.shape)

# ==========================================
# STEP 3: SELECT FEATURES AND TARGET
# ==========================================

features = [
    "store",
    "item",
    "year",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "week_of_year",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_30"
]

target = "sales"

# ==========================================
# STEP 4: CHRONOLOGICAL DATA SPLITTING
# ==========================================

train_data = df[df["date"] < "2016-01-01"]

validation_data = df[
    (df["date"] >= "2016-01-01") &
    (df["date"] < "2017-01-01")
]

X_train = train_data[features]
y_train = train_data[target]

X_val = validation_data[features]
y_val = validation_data[target]

print("\nTRAINING RECORDS:", len(X_train))
print("VALIDATION RECORDS:", len(X_val))

# ==========================================
# STEP 5: REDUCE TRAINING SIZE
# ==========================================

X_train = X_train.sample(
    n=min(100000, len(X_train)),
    random_state=42
)

y_train = y_train.loc[X_train.index]

print("TRAINING SAMPLE:", len(X_train))

# ==========================================
# STEP 6: ENCODE CATEGORICAL FEATURES
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            ["store", "item"]
        )
    ],
    remainder="passthrough"
)

# ==========================================
# STEP 7: CREATE XGBOOST REGRESSOR
# ==========================================

xgb_regressor = XGBRegressor(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.03,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5,
    objective="reg:squarederror",
    eval_metric="mae",
    tree_method="hist",
    n_jobs=2,
    random_state=42
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", xgb_regressor)
    ]
)

# ==========================================
# STEP 8: TRAIN XGBOOST MODEL
# ==========================================

print("\nSTARTING XGBOOST TRAINING...")

model.fit(X_train, y_train)

print("XGBOOST TRAINING COMPLETED!")

# ==========================================
# STEP 9: VALIDATION PREDICTIONS
# ==========================================

predictions = model.predict(X_val)

# ==========================================
# STEP 10: MODEL EVALUATION
# ==========================================

mae = mean_absolute_error(
    y_val, predictions
)

rmse = np.sqrt(
    mean_squared_error(y_val, predictions)
)

r2 = r2_score(
    y_val, predictions
)

print("\n========== XGBOOST RESULTS ==========")

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# ==========================================
# STEP 11: COMPARE WITH RANDOM FOREST
# ==========================================

rf_path = BASE_DIR / "models" / "random_forest_model.pkl"

rf_model = joblib.load(rf_path)

rf_predictions = rf_model.predict(X_val)

rf_mae = mean_absolute_error(
    y_val, rf_predictions
)

rf_rmse = np.sqrt(
    mean_squared_error(y_val, rf_predictions)
)

rf_r2 = r2_score(
    y_val, rf_predictions
)

comparison = pd.DataFrame([
    {
        "Model": "Random Forest",
        "MAE": rf_mae,
        "RMSE": rf_rmse,
        "R2 Score": rf_r2
    },
    {
        "Model": "XGBoost",
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }
])

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

# ==========================================
# STEP 12: SAVE XGBOOST MODEL
# ==========================================

model_dir = BASE_DIR / "models"
model_dir.mkdir(exist_ok=True)

joblib.dump(
    model,
    model_dir / "xgboost_model.pkl"
)

comparison.to_csv(
    model_dir / "model_comparison.csv",
    index=False
)

print("\nXGBOOST MODEL SAVED SUCCESSFULLY!")

print("MODEL LOCATION:")
print(model_dir / "xgboost_model.pkl")

print("\nMODEL COMPARISON SAVED SUCCESSFULLY!")

print("\nXGBOOST TRAINING STAGE COMPLETED!")
