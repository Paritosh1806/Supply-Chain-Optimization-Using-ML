"""Page 2 - Demand forecast explorer."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from scm_engine import config

from . import ui


def render(ctx):
    fr, hist, s = ctx["fr"], ctx["hist"], ctx["s"]
    st.title("Demand Forecast")
    st.caption("XGBoost forecasts with an approximate 90 % band. Choose a single store-item or aggregate.")

    c1, c2, c3 = st.columns(3)
    stores = ["All stores"] + sorted(fr.pairs["store"].unique().tolist())
    items = ["All items"] + sorted(fr.pairs["item"].unique().tolist())
    store = c1.selectbox("Store", stores)
    item = c2.selectbox("Item", items)
    window = c3.slider("History shown (days)", 30, 365, 90, 15)

    mask = np.ones(fr.n_pairs, dtype=bool)
    if store != "All stores":
        mask &= (fr.pairs["store"] == store).to_numpy()
    if item != "All items":
        mask &= (fr.pairs["item"] == item).to_numpy()
    if not mask.any():
        st.warning("No data for that selection.")
        return

    mult = s["demand_mult"]
    f = fr.values[mask].sum(axis=0) * mult
    sigma = np.sqrt((fr.sigma[mask] ** 2).sum())          # independent errors assumption
    lo = np.clip(f - config.BAND_Z * sigma * mult, 0, None)
    hi = f + config.BAND_Z * sigma * mult

    sel = hist
    if store != "All stores":
        sel = sel[sel["store"] == store]
    if item != "All items":
        sel = sel[sel["item"] == item]
    actual = sel.groupby("date")["sales"].sum()
    actual = actual[actual.index > fr.last_history_date - pd.Timedelta(days=window)]

    fig = go.Figure()
    fig.add_scatter(x=actual.index, y=actual.values, name="Actual", line=dict(color="#1f77b4"))
    fig.add_scatter(x=fr.dates, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=fr.dates, y=lo, fill="tonexty", fillcolor="rgba(255,127,14,0.2)", line=dict(width=0),
                    name="~90 % band")
    fig.add_scatter(x=fr.dates, y=f, name="Forecast", line=dict(color="#ff7f0e", width=3))
    ui.show(ui.style_fig(fig, 420, "Actual sales and forecast (units per day)"))

    prev = actual.tail(fr.horizon).sum()
    k = st.columns(4)
    k[0].metric(f"Total next {fr.horizon} days", f"{f.sum():,.0f}", f"{100 * (f.sum() - prev) / prev:+.1f}% vs last {fr.horizon} d" if prev else None)
    k[1].metric("Average per day", f"{f.mean():,.1f}")
    k[2].metric("Peak day", f"{f.max():,.0f}", f"{fr.dates[int(f.argmax())]:%a %d %b}")
    k[3].metric("Lowest day", f"{f.min():,.0f}", f"{fr.dates[int(f.argmin())]:%a %d %b}")
    st.caption(f"Band source: {fr.band_source}. Recursive multi-day forecasts can be less accurate than "
               "the one-day errors used for the band, especially beyond 30 days.")

    left, right = st.columns(2)
    with left:
        dow = pd.DataFrame({"date": fr.dates, "units": f})
        dow["weekday"] = dow["date"].dt.day_name()
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        g = dow.groupby("weekday")["units"].mean().reindex(order).dropna().reset_index()
        fig2 = go.Figure(go.Bar(x=g["weekday"], y=g["units"], marker_color="#2ca02c"))
        ui.show(ui.style_fig(fig2, 300, "Average forecast by weekday"))
    with right:
        out = pd.DataFrame({"date": fr.dates.strftime("%Y-%m-%d"), "forecast": f.round(1),
                            "lower": lo.round(1), "upper": hi.round(1)})
        ui.table(out, height=300)
    csv = out.to_csv(index=False).encode()
    ui.download("Download this forecast (CSV)", csv, "forecast.csv", "text/csv")
