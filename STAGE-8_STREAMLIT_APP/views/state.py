"""Cached resources and shared session state (settings, stock table, recommendations)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from scm_engine import data, forecasting, inventory

HORIZONS = [7, 14, 21, 30, 45, 60]


@st.cache_resource(show_spinner="Loading the trained XGBoost model...")
def get_model():
    return data.load_model()


@st.cache_data(show_spinner="Loading the sales history...")
def get_history() -> pd.DataFrame:
    return data.load_history()


@st.cache_data(show_spinner="Forecasting every store-item pair...")
def get_forecast(horizon: int) -> forecasting.ForecastResult:
    return forecasting.forecast_all(get_model(), get_history(), horizon, data.load_residual_std())


@st.cache_data
def get_store_locations() -> pd.DataFrame:
    return data.load_store_locations()


def sidebar_settings() -> dict:
    """Planning assumptions that apply to every page."""
    sb = st.sidebar
    sb.markdown("### Planning assumptions")
    sb.select_slider("Forecast horizon (days)", options=HORIZONS, value=30, key="horizon",
                     help="Longer horizons are less accurate: each day is predicted from earlier predictions.")
    sb.number_input("Default lead time (days)", 1, 60, 7, key="lead_default",
                    help="Days between placing a purchase order and receiving the goods.")
    sb.select_slider("Service level", options=[0.80, 0.85, 0.90, 0.95, 0.975, 0.99], value=0.95,
                     key="service_default", format_func=lambda x: f"{x:.1%}".replace(".0%", "%"),
                     help="Probability of NOT running out of stock during a replenishment cycle.")
    sb.slider("Order cover (days)", 0, 30, 7, key="cover_days",
              help="Extra days of demand ordered on top of the reorder point. 0 reproduces Stage 7 exactly.")
    sb.slider("Overstock threshold (days of cover)", 14, 120, 30, key="overstock_days")
    sb.slider("What-if demand change", 0.5, 2.0, 1.0, 0.05, key="demand_mult",
              help="1.0 = model forecast. 1.2 simulates a promotion that lifts demand by 20 %.")
    return {k: st.session_state[k] for k in
            ("horizon", "lead_default", "service_default", "cover_days", "overstock_days", "demand_mult")}


def _demo_inventory(fr, seed: int, lead: int, service: float) -> pd.DataFrame:
    return inventory.demo_stock(fr, seed=seed, lead_time_days=lead, service_level=service)


def get_inventory(fr, s: dict) -> pd.DataFrame:
    """Current stock table (demo data until the user uploads/edits real stock)."""
    if "inv_df" not in st.session_state:
        st.session_state["inv_df"] = _demo_inventory(fr, 42, s["lead_default"], s["service_default"])
        st.session_state["inv_source"] = "Demo stock (randomly generated - the dataset has no real stock levels)"
    return st.session_state["inv_df"]


def set_inventory(df: pd.DataFrame, source: str):
    st.session_state["inv_df"] = df.reset_index(drop=True)
    st.session_state["inv_source"] = source
    st.session_state["inv_version"] = st.session_state.get("inv_version", 0) + 1


def compute_recs(fr, inv_df: pd.DataFrame, s: dict, **extra) -> pd.DataFrame:
    return inventory.recommend(fr, inv_df, demand_multiplier=s["demand_mult"], cover_days=s["cover_days"],
                               overstock_days=s["overstock_days"], **extra)
