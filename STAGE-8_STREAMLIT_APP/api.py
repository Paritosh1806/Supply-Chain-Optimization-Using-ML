"""REST API so any ERP / WMS / e-commerce back-end can call the forecasting engine.

Run:      uvicorn api:app --host 0.0.0.0 --port 8000
Docs:     http://localhost:8000/docs      (interactive Swagger UI)

Endpoints
  GET  /health                          engine status
  GET  /forecast/{store}/{item}         demand forecast for one store-item
  POST /inventory/recommendations       reorder point, safety stock, order quantity for a stock table
  POST /routes/plan                     delivery routes for a set of stores

Set the environment variable ``SCM_API_KEY`` to require the header ``X-API-Key``.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from scm_engine import data, erp, forecasting, inventory, routing

app = FastAPI(title="Supply Chain Forecasting API", version="1.0.0",
              description="XGBoost demand forecasting + inventory + route planning.")


def check_key(x_api_key: Optional[str] = Header(default=None)):
    required = os.environ.get("SCM_API_KEY")
    if required and x_api_key != required:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


@lru_cache(maxsize=1)
def _model():
    return data.load_model()


@lru_cache(maxsize=1)
def _history():
    return data.load_history()


@lru_cache(maxsize=8)
def _forecast(horizon: int) -> forecasting.ForecastResult:
    return forecasting.forecast_all(_model(), _history(), horizon, data.load_residual_std())


# ------------------------------------------------------------------ schemas
class StockLine(BaseModel):
    store: int
    item: int
    current_stock: Optional[float] = Field(None, description="Units on hand")
    on_order: float = Field(0, ge=0, description="Units already ordered and not yet received")
    lead_time_days: float = Field(7, ge=1)
    service_level: float = Field(0.95, gt=0.5, lt=1.0)


class InventoryRequest(BaseModel):
    items: list[StockLine]
    horizon_days: int = Field(30, ge=7, le=60)
    cover_days: float = Field(0, ge=0, description="Extra days of demand to order above the reorder point")
    demand_multiplier: float = Field(1.0, gt=0, description="What-if scaling of the forecast")
    overstock_days: float = Field(30, gt=0)


class DepotModel(BaseModel):
    name: str = "Depot"
    lat: float
    lon: float


class StopModel(BaseModel):
    store: int
    name: Optional[str] = None
    lat: float
    lon: float
    demand: float = Field(ge=0)


class RouteRequest(BaseModel):
    depot: DepotModel
    stops: list[StopModel]
    vehicles: int = Field(3, ge=1)
    capacity: float = Field(5000, gt=0)
    speed_kmph: float = 35.0
    service_min: float = 20.0
    cost_per_km: float = 18.0


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    hist = _history()
    return {"status": "ok", "model": "XGBoost pipeline", "last_history_date": str(hist["date"].max().date()),
            "store_item_pairs": int(hist[["store", "item"]].drop_duplicates().shape[0])}


@app.get("/forecast/{store}/{item}", dependencies=[Depends(check_key)])
def forecast(store: int, item: int, horizon_days: int = Query(14, ge=1, le=60)):
    fr = _forecast(max(horizon_days, 30))
    try:
        s = fr.series(store, item).head(horizon_days)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No history for store={store}, item={item}")
    return {"store": store, "item": item, "horizon_days": horizon_days, "band": "~90 %",
            "forecast": [{"date": d.strftime("%Y-%m-%d"), "units": round(u, 2), "lower": round(lo, 2),
                          "upper": round(up, 2)}
                         for d, u, lo, up in zip(s["date"], s["forecast_sales"], s["lower"], s["upper"])]}


@app.post("/inventory/recommendations", dependencies=[Depends(check_key)])
def recommendations(req: InventoryRequest):
    fr = _forecast(req.horizon_days)
    params = pd.DataFrame([i.model_dump() for i in req.items])
    clean, issues = erp.validate_inventory(params, fr.pairs)
    # keep rows with no stock so the response flags them instead of dropping silently
    recs = inventory.recommend(fr, clean, demand_multiplier=req.demand_multiplier,
                               cover_days=req.cover_days, overstock_days=req.overstock_days)
    payload = erp.recommendations_payload(recs, {"horizon_days": req.horizon_days, "issues": issues,
                                                 "last_history_date": str(fr.last_history_date.date())})
    return payload


@app.post("/routes/plan", dependencies=[Depends(check_key)])
def plan(req: RouteRequest):
    stops = pd.DataFrame([s.model_dump() for s in req.stops])
    if stops.empty:
        raise HTTPException(status_code=422, detail="stops must not be empty")
    stops["name"] = stops["name"].fillna(stops["store"].map(lambda s: f"Store {s}"))
    p = routing.plan_routes(req.depot.model_dump(), stops, vehicles=req.vehicles, capacity=req.capacity,
                            speed_kmph=req.speed_kmph, service_min=req.service_min,
                            cost_per_km=req.cost_per_km)
    return {"total_km": round(p.total_km, 2), "direct_km": round(p.direct_km, 2),
            "savings_pct": round(p.savings_pct, 1), "vehicles_needed": p.vehicles_needed,
            "warnings": p.warnings,
            "routes": [{**{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()},
                        "stops": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items()}
                                  for s in p.stops[p.stops.route == r["route"]].to_dict("records")]}
                       for r in p.routes.rename(columns={"stops": "n_stops"}).to_dict("records")]}
