

import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# STEP 1: LOAD PROCESSED DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    BASE_DIR / "processed_data" /
    "processed_supply_chain_data.csv",
    parse_dates=["date"]
)

print("DATASET LOADED SUCCESSFULLY!")
print("Dataset shape:", df.shape)


# ==========================================
# STEP 2: DEFINE FEATURES AND TARGET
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
# STEP 3: CHRONOLOGICAL DATA SPLITTING
# ==========================================

train_data = df[df["date"] < "2016-01-01"]

validation_data = df[
    (df["date"] >= "2016-01-01") &
    (df["date"] < "2017-01-01")
]

test_data = df[df["date"] >= "2017-01-01"]

X_train = train_data[features]
y_train = train_data[target]
# Reduce training data for faster execution

X_train = X_train.sample(
    n=min(100000, len(X_train)),
    random_state=42
)

y_train = y_train.loc[X_train.index]

print("Training sample size:", len(X_train))

X_val = validation_data[features]
y_val = validation_data[target]

X_test = test_data[features]
y_test = test_data[target]

print("\nDATA SPLITTING SUMMARY")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))


# ==========================================
# STEP 4: ENCODE CATEGORICAL FEATURES
# ==========================================

categorical_features = ["store", "item"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# ==========================================
# STEP 5: CREATE RANDOM FOREST MODEL
# ==========================================
rf_model = RandomForestRegressor(
    n_estimators=30,
    max_depth=12,
    min_samples_leaf=10,
    max_features=0.7,
    random_state=42,
    n_jobs=2
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", rf_model)
    ]
)


# ==========================================
# STEP 6: TRAIN THE MODEL
# ==========================================

print("\nSTARTING RANDOM FOREST TRAINING...")

model.fit(X_train, y_train)

print("MODEL TRAINING COMPLETED!")


# ==========================================
# STEP 7: VALIDATION PREDICTIONS
# ==========================================

val_predictions = model.predict(X_val)


# ==========================================
# STEP 8: VALIDATION EVALUATION
# ==========================================

val_mae = mean_absolute_error(
    y_val, val_predictions
)

val_rmse = np.sqrt(
    mean_squared_error(y_val, val_predictions)
)

val_r2 = r2_score(
    y_val, val_predictions
)

# Seasonal naive baseline: predict using
# sales from the same weekday last week.

baseline_predictions = X_val["lag_7"]

baseline_mae = mean_absolute_error(
    y_val, baseline_predictions
)

print("\n========== VALIDATION RESULTS ==========")

print("Random Forest MAE:", val_mae)
print("Random Forest RMSE:", val_rmse)
print("Random Forest R2:", val_r2)

print("\nSeasonal Naive Baseline MAE:", baseline_mae)


# ==========================================
# STEP 9: FINAL TEST EVALUATION
# ==========================================

# Test data is used only after validation.

test_predictions = model.predict(X_test)

test_mae = mean_absolute_error(
    y_test, test_predictions
)

test_rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

test_r2 = r2_score(
    y_test, test_predictions
)

print("\n========== FINAL TEST RESULTS ==========")

print("Test MAE:", test_mae)
print("Test RMSE:", test_rmse)
print("Test R2:", test_r2)


# ==========================================
# STEP 10: SAVE TRAINED MODEL
# ==========================================

model_dir = BASE_DIR / "models"
model_dir.mkdir(exist_ok=True)

model_path = model_dir / "random_forest_model.pkl"

joblib.dump(model, model_path)

print("\nMODEL SAVED SUCCESSFULLY!")
print("Location:", model_path)

print("\nMODEL TRAINING STAGE COMPLETED!")
