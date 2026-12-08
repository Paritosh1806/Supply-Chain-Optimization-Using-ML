# Stage 8 - Streamlit Application, Inventory Planning, Route Optimization and ERP Layer

An interactive dashboard on top of the Stage 5 XGBoost model and the Stage 6/7 results.
It can be used **standalone** (this dashboard) or **plugged into an ERP** (REST API / CSV / JSON / Python library).

## Quick start

From the project root (the folder that contains `models/`, `prepared_data/`, ...):

```bash
pip install -r STAGE-8_STREAMLIT_APP/requirements.txt
cd STAGE-8_STREAMLIT_APP
streamlit run app.py
```

Windows: double-click `run_app.bat`. macOS/Linux: `./run_app.sh`.
The app opens at http://localhost:8501.

The sales history is read from `prepared_data/supply_chain_data.csv` (or `dataset/train.csv`).
If neither exists (for example after cloning from GitHub, where the big CSVs are excluded) the app falls back
to `data_cache/history_last_400d.csv`, which gives identical forecasts.

## Pages

| Page | What it does |
|---|---|
| Overview | KPIs, total demand curve, demand by store and item, stock-status mix, most urgent items |
| Demand Forecast | Any store/item (or all) for 7-60 days, ~90 % band, weekday pattern, CSV download |
| Expected Stock | Day-by-day projected stock, reorder point, stock-out date, "order by" date, delivery and order markers |
| Inventory Optimizer | Safety stock, reorder point, order quantity for all 500 store-items; upload ERP stock (any column names), edit in a table, what-if analysis, EOQ, CSV/JSON/purchase-order download |
| Route Optimization | Delivery routes from the warehouse to stores (vehicle count, capacity, speed, cost), map, savings vs separate trips |
| Model Performance | Stage 6 metrics, actual vs predicted, error by month, error distribution, feature importance |
| ERP Integration | Integration options, data contract, REST API examples, exports |
| How It Works | Live worked example for one store-item, from raw sales to order quantity (see `MODEL_GUIDE.md`) |

Sidebar assumptions (horizon, lead time, service level, order cover, overstock threshold, what-if demand change)
apply to every page.

## Folder layout

```
STAGE-8_STREAMLIT_APP/
├── app.py                  Streamlit entry point
├── views/                  one file per page + shared UI/state helpers
├── scm_engine/             the decision engine (no Streamlit code)
│   ├── forecasting.py      vectorised recursive XGBoost forecasting
│   ├── inventory.py        safety stock, reorder point, order qty, stock projection
│   ├── routing.py          Clarke-Wright savings + 2-opt route optimisation
│   ├── erp.py              column mapping, validation, JSON/CSV export
│   └── data.py, config.py
├── api.py                  FastAPI service for ERP / third-party systems
├── config/                 store_locations.csv (SAMPLE coordinates), residual_std.csv
├── sample_data/            inventory_sample.csv (demo stock)
├── data_cache/             last 400 days of sales (lets the app run without the 90 MB files)
├── tools/build_assets.py   regenerates the small files above
├── tests/                  30 automated tests
├── MODEL_GUIDE.md          how the model works + worked example (for the evaluator)
├── Dockerfile
├── run_app.bat / run_app.sh / run_api.bat / run_api.sh
└── requirements.txt
```

## Using it with an ERP

1. **Files** - export stock from the ERP (CSV/Excel/JSON, any headers) -> *Inventory Optimizer -> Stock data -> Upload*
   -> map columns (guessed automatically) -> download recommendations as CSV/JSON.
2. **REST API** - `uvicorn api:app --port 8000`, then `POST /inventory/recommendations` (docs at `/docs`).
   Set `SCM_API_KEY` to require an `X-API-Key` header.
3. **Python** - `from scm_engine import forecasting, inventory` inside another Python system.

Docker: `docker build -t scm-app -f STAGE-8_STREAMLIT_APP/Dockerfile .` (from the project root), then
`docker run -p 8501:8501 scm-app` (dashboard) or `docker run -p 8000:8000 scm-app uvicorn api:app --host 0.0.0.0 --port 8000` (API).

## Important assumptions (state these in the report/viva)

* The dataset has **no stock levels, lead times, costs or store addresses**. The app uses *demo* stock (random),
  a default 7-day lead time and 95 % service level, and **sample** store coordinates. Replace them with real data
  through the upload / edit screens.
* Safety stock uses the standard-deviation of the last 30 days of sales (same as Stage 7).
* The forecast band comes from one-day-ahead errors on 2017; multi-day recursive forecasts can be less accurate,
  especially beyond 30 days.
* Route distances are straight-line (haversine); real road distance is typically 20-40 % longer.
* Order cover defaults to 7 days in the app. Set it to 0 in the sidebar to reproduce the Stage 7 numbers exactly
  (a test checks this).

## Tests

```bash
cd STAGE-8_STREAMLIT_APP
python -m pytest tests -q
```

Covers: forecasts identical to Stage 7 (15,000 rows), inventory formulas identical to Stage 7, status logic,
stock-projection conservation, route capacity/coverage, ERP column mapping and validation, REST API,
history-cache fidelity, and a headless render of every dashboard page.
