"""Loading of the sales history, the trained model and small lookup tables."""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import pandas as pd

from . import config


class MissingDataError(FileNotFoundError):
    """Raised when neither the full dataset nor the bundled cache can be found."""


def find_history_path() -> Path:
    for path in config.HISTORY_CANDIDATES:
        if path.exists():
            return path
    tried = "\n".join(f"  - {p}" for p in config.HISTORY_CANDIDATES)
    raise MissingDataError(
        "No sales history file found. Place the Kaggle train.csv in dataset/ "
        "or run Stage 2 first. Looked for:\n" + tried
    )


def load_history(path: Path | None = None) -> pd.DataFrame:
    """Return the daily sales history with columns date, store, item, sales."""
    path = Path(path) if path else find_history_path()
    df = pd.read_csv(path, parse_dates=["date"])
    missing = {"date", "store", "item", "sales"} - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    df = df[["date", "store", "item", "sales"]].copy()
    df["store"] = df["store"].astype(int)
    df["item"] = df["item"].astype(int)
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce").fillna(0.0)
    return df.sort_values(["store", "item", "date"]).reset_index(drop=True)


def load_model(path: Path | None = None):
    """Load the Stage 5 XGBoost pipeline (preprocessor + regressor)."""
    path = Path(path) if path else config.MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"XGBoost model not found at {path}. Run STAGE-5_MODEL_TRAINING/train_xgboost.py."
        )
    with warnings.catch_warnings():
        # Pickles written by an older xgboost version trigger a harmless notice.
        warnings.simplefilter("ignore")
        return joblib.load(path)


def load_residual_std() -> pd.Series | None:
    """Per store-item standard deviation of the model's 2017 test errors."""
    if not config.RESIDUAL_STD_CSV.exists():
        return None
    df = pd.read_csv(config.RESIDUAL_STD_CSV)
    return df.set_index(["store", "item"])["residual_std"]


def load_store_locations() -> pd.DataFrame:
    """Depot + store coordinates (sample values - replace with real ones)."""
    return pd.read_csv(config.STORE_LOCATIONS_CSV)
