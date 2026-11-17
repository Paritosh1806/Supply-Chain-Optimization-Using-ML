"""
STAGE 7 - DEMAND FORECASTING AND INVENTORY DECISION SUPPORT

Uses the saved XGBoost pipeline and historical sales only.
The supplied dataset has no on-hand inventory, supplier lead-time,
purchase cost, or delivery-location fields. Therefore, inventory inputs
are generated as an editable template and must be filled with real values.

Run:
    python stage7_optimizer.py --horizon 30
"""
from pathlib import Path
from statistics import NormalDist
import argparse
import warnings

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "processed_data" / "processed_supply_chain_data.csv"
MODEL_PATH = ROOT / "models" / "xgboost_model.pkl"
OUT = ROOT / "stage6_7_outputs"

OUT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "store", "item", "year", "month", "day", "day_of_week",
    "day_of_year", "week_of_year", "is_weekend", "lag_1", "lag_7",
    "lag_30", "rolling_mean_7", "rolling_mean_14", "rolling_mean_30"
]

def feature_row(store, item, day, history):
    ts = pd.Timestamp(day)
    vals = np.asarray(history, dtype=float)
    iso_week = int(ts.isocalendar().week)
    return {
        "store": int(store), "item": int(item),
        "year": ts.year, "month": ts.month, "day": ts.day,
        "day_of_week": ts.day_of_week,"day_of_year": ts.day_of_year,
        "week_of_year": iso_week,"is_weekend": int(ts.day_of_week >= 5),
        "lag_1": float(vals[-1]), "lag_7": float(vals[-7]),
        "lag_30": float(vals[-30]),
        "rolling_mean_7": float(vals[-7:].mean()),
        "rolling_mean_14": float(vals[-14:].mean()),
        "rolling_mean_30": float(vals[-30:].mean())
    }

def build_forecasts(df, model, horizon):
    latest_date = pd.Timestamp(df["date"].max())
    forecasts = []
    # Input data must have a full trailing 30-day history per store/item.
    for (store, item), group in df.sort_values("date").groupby(["store", "item"]):
        group = group.sort_values("date")
        history = group["sales"].astype(float).tolist()
        if len(history) < 30:
            warnings.warn(f"Skipping store={store}, item={item}: fewer than 30 history rows")
            continue
        for step in range(1, horizon + 1):
            target_date = latest_date + pd.Timedelta(days=step)
            X = pd.DataFrame([feature_row(store, item, target_date, history)])[FEATURES]
            prediction = max(0.0, float(model.predict(X)[0]))
            forecasts.append({
                "date": target_date, "store": int(store), "item": int(item),
                "forecast_sales": prediction
            })
            history.append(prediction)
    return pd.DataFrame(forecasts)

def create_inventory_template(df):
    pairs = df[["store", "item"]].drop_duplicates().sort_values(["store", "item"])
    template_path = OUT / "inventory_parameters_template.csv"
    if not template_path.exists():
        template = pairs.copy()
        template["current_stock"] = np.nan  # Must be supplied by the business/user.
        template["lead_time_days"] = 7      # Editable demonstration assumption.
        template["service_level"] = 0.95   # Editable 95% service-level assumption.
        template.to_csv(template_path, index=False)
    return template_path

def inventory_recommendations(forecasts, history_df, parameter_path):
    params = pd.read_csv(parameter_path)
    required = {"store", "item", "current_stock", "lead_time_days", "service_level"}
    missing = required - set(params.columns)
    if missing:
        raise ValueError(f"Inventory parameter file missing columns: {sorted(missing)}")
    params["store"] = params["store"].astype(int)
    params["item"] = params["item"].astype(int)
    forecasts = forecasts.copy()
    forecasts["date"] = pd.to_datetime(forecasts["date"])
    rows = []
    for p in params.itertuples(index=False):
        key_hist = history_df[(history_df.store == p.store) & (history_df.item == p.item)]
        key_fc = forecasts[(forecasts.store == p.store) & (forecasts.item == p.item)].sort_values("date")
        if key_hist.empty or key_fc.empty:
            continue
        lead = max(1, int(p.lead_time_days))
        service = float(p.service_level)
        if not (0.50 < service < 1.0):
            raise ValueError(f"service_level must be >0.50 and <1.0 for store={p.store}, item={p.item}")
        if lead > len(key_fc):
            lead = len(key_fc)
            lead_note = "Lead time exceeds forecast horizon; demand coverage capped at forecast horizon."
        else:
            lead_note = ""
        demand_during_lead = float(key_fc.head(lead)["forecast_sales"].sum())
        recent = key_hist.sort_values("date")["sales"].tail(30).astype(float)
        daily_std = float(recent.std(ddof=1)) if len(recent) > 1 else 0.0
        z = NormalDist().inv_cdf(service)
        safety_stock = z * daily_std * np.sqrt(lead)
        reorder_point = demand_during_lead + safety_stock
        current_stock = pd.to_numeric(pd.Series([p.current_stock]), errors="coerce").iloc[0]
        if pd.isna(current_stock):
            status = "CONFIGURE_CURRENT_STOCK"
            order_qty = np.nan
        else:
            order_qty = max(0.0, reorder_point - float(current_stock))
            status = "REORDER" if float(current_stock) <= reorder_point else "STOCK_OK"
        rows.append({
            "store": p.store, "item": p.item,
            "current_stock": current_stock,
            "lead_time_days_used": lead,
            "service_level": service,
            "forecast_demand_during_lead_time": demand_during_lead,
            "estimated_safety_stock": safety_stock,
            "estimated_reorder_point": reorder_point,
            "recommended_order_qty": order_qty,
            "status": status,
            "note": lead_note or "Safety stock uses recent 30-day sales variability; replace assumptions with operational data."
        })
    return pd.DataFrame(rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, choices=[7, 14, 30], default=30)
    parser.add_argument("--inventory-parameters", type=Path, default=None)
    args = parser.parse_args()
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Processed dataset not found: {DATA_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"XGBoost model not found: {MODEL_PATH}. Run xgboost_model.py first.")
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    model = joblib.load(MODEL_PATH)
    forecast = build_forecasts(df, model, args.horizon)
    if forecast.empty:
        raise RuntimeError("No forecasts generated; check historical data.")
    forecast.to_csv(OUT / f"demand_forecast_{args.horizon}d.csv", index=False)
    daily = forecast.groupby("date", as_index=False)["forecast_sales"].sum()
    daily.to_csv(OUT / f"daily_demand_summary_{args.horizon}d.csv", index=False)

    params_path = args.inventory_parameters or create_inventory_template(df)
    if not params_path.exists():
        raise FileNotFoundError(f"Inventory parameter file not found: {params_path}")
    recs = inventory_recommendations(forecast, df, params_path)
    recs.to_csv(OUT / "inventory_recommendations.csv", index=False)

    print("\nSTAGE 7 - OPTIMIZATION OUTPUTS CREATED")
    print(f"Forecast horizon: {args.horizon} days")
    print(f"Forecast rows: {len(forecast):,}")
    print(f"Forecast CSV: {OUT / f'demand_forecast_{args.horizon}d.csv'}")
    print(f"Inventory template: {params_path}")
    print(f"Inventory recommendations: {OUT / 'inventory_recommendations.csv'}")
    print("\nIMPORTANT: Fill current_stock with real on-hand stock before using order quantities.")
    print("Lead time (7 days) and service level (95%) are editable starting assumptions, not dataset facts.")

if __name__ == "__main__":
    main()
