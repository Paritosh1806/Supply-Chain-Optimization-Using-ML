"""AI-Based Supply Chain Optimization - Stage 8 Streamlit application.

Run from this folder:
    streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scm_engine.data import MissingDataError  # noqa: E402
from views import (erp_integration, forecast, guide, inventory_page, overview,  # noqa: E402
                   performance, routes, state, stock)

st.set_page_config(page_title="Supply Chain Optimization", page_icon="📦", layout="wide")

PAGES = {
    "📊 Overview": overview.render,
    "📈 Demand Forecast": forecast.render,
    "📦 Expected Stock": stock.render,
    "🧮 Inventory Optimizer": inventory_page.render,
    "🚚 Route Optimization": routes.render,
    "🎯 Model Performance": performance.render,
    "🔌 ERP Integration": erp_integration.render,
    "🎓 How It Works": guide.render,
}

st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.6rem; }
.block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)


def main():
    st.sidebar.title("📦 Supply Chain AI")
    page = st.sidebar.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.sidebar.divider()
    settings = state.sidebar_settings()
    st.sidebar.divider()
    st.sidebar.caption("XGBoost demand forecasting · Inventory optimization · Route planning")

    try:
        hist = state.get_history()
        fr = state.get_forecast(settings["horizon"])
    except MissingDataError as exc:
        st.error(str(exc))
        st.stop()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    if fr.skipped:
        st.sidebar.warning(f"{len(fr.skipped)} store-item pair(s) skipped (short history).")

    inv = state.get_inventory(fr, settings)
    recs = state.compute_recs(fr, inv, settings)
    ctx = {"fr": fr, "hist": hist, "inv": inv, "recs": recs, "s": settings}
    PAGES[page](ctx)


main()
