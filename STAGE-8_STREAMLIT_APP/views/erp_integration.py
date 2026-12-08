"""Page 7 - ERP / third-party integration."""
import json

import pandas as pd
import streamlit as st

from scm_engine import config, erp

from . import ui

CURL = """# 1) health check
curl http://localhost:8000/health

# 2) 14-day forecast for store 3, item 12
curl "http://localhost:8000/forecast/3/12?horizon_days=14"

# 3) reorder recommendations for a stock table coming from your ERP
curl -X POST http://localhost:8000/inventory/recommendations \\
  -H "Content-Type: application/json" \\
  -d '{"horizon_days": 30, "cover_days": 7,
       "items": [{"store": 1, "item": 1, "current_stock": 45, "on_order": 0,
                  "lead_time_days": 7, "service_level": 0.95}]}'
"""

PY = """import requests
BASE = "http://localhost:8000"          # add headers={"X-API-Key": "..."} if SCM_API_KEY is set

stock = [{"store": 1, "item": 1, "current_stock": 45, "lead_time_days": 7}]
reply = requests.post(f"{BASE}/inventory/recommendations",
                      json={"horizon_days": 30, "items": stock}, timeout=60).json()
for line in reply["items"]:
    if line["status"] in ("REORDER", "STOCKOUT_RISK"):
        print("Create PO:", line["store"], line["item"], line["recommended_order_qty"])
"""


def render(ctx):
    fr, recs, s = ctx["fr"], ctx["recs"], ctx["s"]
    st.title("ERP & Third-Party Integration")
    st.caption("The engine is separate from this screen, so it can be plugged into an existing ERP, WMS or web shop - "
               "or used standalone through this dashboard.")

    t1, t2, t3, t4 = st.tabs(["Integration options", "Data contract", "REST API", "Export now"])

    with t1:
        st.markdown("""
| Option | How it works | Best for |
|---|---|---|
| **File exchange** | ERP exports stock as CSV / Excel / JSON → upload on the *Inventory Optimizer* page (column mapping is automatic) → download recommendations as CSV / JSON → import into ERP | Quick start, no IT work |
| **REST API** (`api.py`) | ERP calls `POST /inventory/recommendations` with its stock lines and receives the reorder plan as JSON | SAP, Odoo, ERPNext, Dynamics, Tally add-ons, custom systems |
| **Python library** (`scm_engine/`) | `from scm_engine import forecasting, inventory` inside the other system's code | Embedding in a Python back-end |
| **Standalone** | Run `streamlit run app.py` - this dashboard is the front-end | Small shops without an ERP |
        """)
        st.info("The same maths runs in all four options, so results are identical wherever you use the engine.")

    with t2:
        st.markdown("**Input (ERP → engine)** - one row per store-item:")
        schema = pd.DataFrame([
            ["store", "Yes", "integer", "Store / warehouse id (must exist in the trained data: 1-10)"],
            ["item", "Yes", "integer", "Item / SKU id (1-50)"],
            ["current_stock", "Yes", "number", "Units on hand now"],
            ["on_order", "No (0)", "number", "Units ordered and not yet received"],
            ["lead_time_days", "No (7)", "number", "Days from purchase order to delivery"],
            ["service_level", "No (0.95)", "number", "Target in-stock probability; 95 is accepted as 0.95"],
        ], columns=["Field", "Required", "Type", "Meaning"])
        ui.table(schema)
        template = pd.DataFrame({"store": [1, 1], "item": [1, 2], "current_stock": [45, 120], "on_order": [0, 0],
                                 "lead_time_days": [7, 5], "service_level": [0.95, 0.95]})
        ui.download("Download CSV template", erp.to_csv_bytes(template), "inventory_template.csv", "text/csv")
        st.markdown("**Output (engine → ERP)** - JSON document, one object per line:")
        sample = recs.head(2)
        st.code(json.dumps(erp.recommendations_payload(sample, {"horizon_days": fr.horizon}), indent=2), language="json")
        st.markdown("Status values: `STOCKOUT_RISK`, `REORDER`, `STOCK_OK`, `OVERSTOCK`, `CONFIGURE_CURRENT_STOCK`.")

    with t3:
        st.markdown("Start the API in a second terminal (from the `STAGE-8_STREAMLIT_APP` folder):")
        st.code("uvicorn api:app --host 0.0.0.0 --port 8000", language="bash")
        st.markdown("Interactive documentation is then available at `http://localhost:8000/docs`. "
                    "Set the environment variable `SCM_API_KEY` to require an `X-API-Key` header.")
        st.markdown("**curl**")
        st.code(CURL, language="bash")
        st.markdown("**Python**")
        st.code(PY, language="python")

    with t4:
        st.markdown("Download the current results (uses the horizon and assumptions from the sidebar).")
        c = st.columns(3)
        with c[0]:
            ui.download("Recommendations (CSV)", erp.to_csv_bytes(recs), "inventory_recommendations.csv", "text/csv")
        with c[1]:
            payload = erp.recommendations_payload(recs, {"horizon_days": fr.horizon, "cover_days": s["cover_days"],
                                                         "demand_multiplier": s["demand_mult"]})
            ui.download("Recommendations (JSON)", erp.to_json_bytes(payload), "inventory_recommendations.json", "application/json")
        with c[2]:
            ui.download("Forecast, all items (CSV)", erp.to_csv_bytes(fr.long()), f"demand_forecast_{fr.horizon}d.csv", "text/csv")
