"""Central paths and constants for the Stage 8 application.

The application lives in ``STAGE-8_STREAMLIT_APP/`` inside the project root.
Set the environment variable ``SCM_PROJECT_ROOT`` to point the app at a
different project folder (useful when embedding the engine in another system).
"""
from __future__ import annotations

import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("SCM_PROJECT_ROOT", APP_DIR.parent)).resolve()

# --- trained model and Stage 6/7 results ------------------------------------
MODEL_PATH = ROOT / "models" / "xgboost_model.pkl"
STAGE_OUT = ROOT / "stage6_7_outputs"
MODEL_EVAL_CSV = STAGE_OUT / "model_evaluation.csv"
FEATURE_IMPORTANCE_CSV = STAGE_OUT / "feature_importance.csv"
TEST_PREDICTIONS_CSV = STAGE_OUT / "test_predictions_2017.csv"

# --- sales history (first one that exists is used) ---------------------------
HISTORY_CANDIDATES = [
    ROOT / "prepared_data" / "supply_chain_data.csv",
    ROOT / "dataset" / "train.csv",
    APP_DIR / "data_cache" / "history_last_400d.csv",
]

# --- files shipped with Stage 8 ----------------------------------------------
STORE_LOCATIONS_CSV = APP_DIR / "config" / "store_locations.csv"
RESIDUAL_STD_CSV = APP_DIR / "config" / "residual_std.csv"
SAMPLE_DIR = APP_DIR / "sample_data"

# Must match the feature list used in Stage 5/6/7 (same order).
FEATURES = [
    "store", "item", "year", "month", "day", "day_of_week",
    "day_of_year", "week_of_year", "is_weekend", "lag_1", "lag_7",
    "lag_30", "rolling_mean_7", "rolling_mean_14", "rolling_mean_30",
]

HISTORY_WINDOW = 30          # days of history needed by lag_30 / rolling_mean_30
BAND_Z = 1.645               # ~90 % two-sided band
