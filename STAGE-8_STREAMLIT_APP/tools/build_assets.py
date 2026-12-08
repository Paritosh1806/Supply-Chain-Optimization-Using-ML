"""One-off helper that (re)creates the small files shipped with Stage 8.

    python tools/build_assets.py

Creates
  config/residual_std.csv                 per store-item std of the XGBoost 2017 test errors
  data_cache/history_last_400d.csv        last 400 days of sales (lets the app run without the 90 MB dataset)
  config/store_locations.csv              SAMPLE depot/store coordinates (only if missing)
  sample_data/inventory_sample.csv        SAMPLE stock levels for the demo (only if missing)
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from scm_engine import config, data, forecasting, inventory  # noqa: E402


def residuals():
    pred = pd.read_csv(config.TEST_PREDICTIONS_CSV, usecols=["model", "store", "item", "actual_sales", "predicted_sales"])
    pred = pred[pred["model"] == "XGBoost"]
    err = pred["actual_sales"] - pred["predicted_sales"]
    out = (err.groupby([pred["store"], pred["item"]]).std(ddof=1).rename("residual_std").reset_index())
    out.to_csv(config.RESIDUAL_STD_CSV, index=False)
    print("residual_std.csv:", len(out), "rows")


def history_cache():
    df = data.load_history()
    cut = df["date"].max() - pd.Timedelta(days=399)
    df[df["date"] >= cut].to_csv(APP / "data_cache" / "history_last_400d.csv", index=False)
    print("history cache:", int((df["date"] >= cut).sum()), "rows")


def store_locations():
    if config.STORE_LOCATIONS_CSV.exists():
        return
    rows = [
        (0, "Central Warehouse (depot)", 12.9850, 77.5530),
        (1, "Store 1", 12.9352, 77.6245), (2, "Store 2", 13.0358, 77.5970),
        (3, "Store 3", 12.9121, 77.5846), (4, "Store 4", 13.0827, 77.5400),
        (5, "Store 5", 12.9784, 77.6408), (6, "Store 6", 12.8438, 77.6630),
        (7, "Store 7", 13.0050, 77.7000), (8, "Store 8", 12.9279, 77.5010),
        (9, "Store 9", 13.1007, 77.5963), (10, "Store 10", 12.9988, 77.4720),
    ]
    pd.DataFrame(rows, columns=["store", "name", "lat", "lon"]).to_csv(config.STORE_LOCATIONS_CSV, index=False)


def sample_inventory():
    path = config.SAMPLE_DIR / "inventory_sample.csv"
    if path.exists():
        return
    hist = data.load_history()
    fr = forecasting.forecast_all(data.load_model(), hist, 7)
    inventory.demo_stock(fr).to_csv(path, index=False)


if __name__ == "__main__":
    residuals()
    history_cache()
    store_locations()
    sample_inventory()
