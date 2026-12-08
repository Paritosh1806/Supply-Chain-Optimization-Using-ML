"""Page 5 - Interactive delivery-route optimisation."""
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from scm_engine import routing

from . import state, ui

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"]


def _map(depot, plan):
    use_new = hasattr(go, "Scattermap")
    Scatter = go.Scattermap if use_new else go.Scattermapbox
    fig = go.Figure()
    for r in plan.routes.itertuples():
        stops = plan.stops[plan.stops.route == r.route].sort_values("sequence")
        lat = [depot["lat"]] + stops["lat"].tolist() + [depot["lat"]]
        lon = [depot["lon"]] + stops["lon"].tolist() + [depot["lon"]]
        color = COLORS[(r.route - 1) % len(COLORS)] if r.assigned else "#444444"
        fig.add_trace(Scatter(lat=lat, lon=lon, mode="lines", line=dict(width=4, color=color), name=r.vehicle,
                              hoverinfo="skip"))
        fig.add_trace(Scatter(lat=stops["lat"], lon=stops["lon"], mode="markers+text",
                              marker=dict(size=14, color=color), text=stops["sequence"].astype(str),
                              textfont=dict(color="white", size=10), showlegend=False,
                              hovertext=[f"{n}<br>{u:,.0f} units<br>{r.vehicle} - stop {q}"
                                         for n, u, q in zip(stops["name"], stops["deliver_units"], stops["sequence"])],
                              hoverinfo="text"))
    fig.add_trace(Scatter(lat=[depot["lat"]], lon=[depot["lon"]], mode="markers",
                          marker=dict(size=20, color="black", symbol="warehouse" if use_new else "circle"),
                          name="Depot", hovertext=[depot["name"]], hoverinfo="text"))
    all_lat = plan.stops["lat"].tolist() + [depot["lat"]]
    all_lon = plan.stops["lon"].tolist() + [depot["lon"]]
    lat_span = max(max(all_lat) - min(all_lat), 0.01)
    lon_span = max(max(all_lon) - min(all_lon), 0.01)
    center = dict(lat=(max(all_lat) + min(all_lat)) / 2, lon=(max(all_lon) + min(all_lon)) / 2)
    # fit the whole plan in a ~1000 x 520 px map (map tiles are 512 px per zoom level)
    zoom = min(math.log2(1082 / lon_span), math.log2(562 * math.cos(math.radians(center["lat"])) / lat_span)) - 1.4
    zoom = max(2.0, min(15.0, zoom))
    if use_new:
        fig.update_layout(map=dict(style="open-street-map", center=center, zoom=zoom))
    else:
        fig.update_layout(mapbox=dict(style="open-street-map", center=center, zoom=zoom))
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01,
                                  bgcolor="rgba(255,255,255,0.8)"))
    return fig


def render(ctx):
    fr, recs, s = ctx["fr"], ctx["recs"], ctx["s"]
    st.title("Route Optimization")
    st.caption("Plan the delivery trucks from the warehouse to the stores that need replenishment.")
    ui.info_box("The dataset has no store addresses. The coordinates below are **sample values** - edit them "
                "(or upload your own) before using the plan. Distances are straight-line (haversine); real road "
                "distance is usually 20-40 % longer.")

    c = st.columns(4)
    basis = c[0].radio("Delivery quantity per store", ["Recommended order qty", "Forecast demand"], help=
                       "Recommended order qty = sum of order quantities for the store (needs stock data). "
                       "Forecast demand = expected sales over the days you choose.")
    days = c[1].slider("Forecast days to cover", 1, fr.horizon, min(7, fr.horizon), disabled=basis.startswith("Rec"))
    vehicles = c[2].number_input("Vehicles available", 1, 20, 8)
    capacity = c[3].number_input("Vehicle capacity (units)", 100, 200000, 8000, 100)
    c = st.columns(3)
    speed = c[0].number_input("Average speed (km/h)", 10, 90, 35)
    service = c[1].number_input("Unloading time per stop (min)", 0, 180, 20)
    cost_km = c[2].number_input("Cost per km", 0.0, 1000.0, 18.0, 1.0)

    if basis.startswith("Rec"):
        per_store = recs.groupby("store")["recommended_order_qty"].sum(min_count=1).fillna(0.0)
    else:
        per_store = pd.Series(fr.values[:, :days].sum(axis=1) * s["demand_mult"], index=fr.pairs["store"]).groupby(level=0).sum()

    if "locations" not in st.session_state:
        st.session_state["locations"] = state.get_store_locations().copy()
    with st.expander("Depot and store locations (editable)", expanded=False):
        loc = st.data_editor(st.session_state["locations"], hide_index=True, key="loc_editor",
                             disabled=["store"], **ui.stretch())
        st.session_state["locations"] = loc
        up = st.file_uploader("...or upload a CSV with columns store,name,lat,lon (store 0 = depot)", type="csv")
        if up is not None:
            new = pd.read_csv(up)
            if {"store", "name", "lat", "lon"} <= set(new.columns) and (new["store"] == 0).any():
                st.session_state["locations"] = new
                st.rerun()
            else:
                st.error("File needs columns store,name,lat,lon and one row with store = 0 for the depot.")

    loc = st.session_state["locations"]
    depot = loc[loc["store"] == 0].iloc[0].to_dict()
    stores = loc[loc["store"] != 0].copy()
    stores["demand"] = stores["store"].map(per_store).fillna(0.0)

    need = float(stores["demand"].sum())
    st.markdown(f"**Delivery quantities used for planning** - total {need:,.0f} units, "
                f"so at least {int(-(-need // capacity))} full vehicle load(s) of {capacity:,.0f} units.")
    ui.table(stores[["store", "name", "demand"]].rename(columns={"demand": "units to deliver"}).round(0), height=200)

    if stores["demand"].sum() <= 0:
        st.success("Nothing to deliver with the current settings - no store needs replenishment.")
        return
    try:
        plan = routing.plan_routes(depot, stores, vehicles=int(vehicles), capacity=float(capacity),
                                   speed_kmph=float(speed), service_min=float(service), cost_per_km=float(cost_km))
    except ValueError as exc:
        st.error(str(exc))
        return

    for w in plan.warnings:
        st.warning(w)
    k = st.columns(5)
    k[0].metric("Routes", plan.vehicles_needed)
    k[1].metric("Total distance", f"{plan.total_km:,.1f} km")
    k[2].metric("Saved vs separate trips", f"{plan.savings_pct:.0f}%", f"{plan.direct_km - plan.total_km:,.0f} km")
    k[3].metric("Total cost", f"{plan.routes['cost'].sum():,.0f}")
    k[4].metric("Units delivered", f"{plan.routes['load_units'].sum():,.0f}")

    st.plotly_chart(_map(depot, plan), **ui.stretch())

    st.subheader("Routes")
    r = plan.routes.copy()
    r = r[["vehicle", "stops", "load_units", "capacity_used_pct", "distance_km", "drive_hours", "cost"]]
    ui.table(r.style.format({"load_units": "{:,.0f}", "capacity_used_pct": "{:.0f}%", "distance_km": "{:.1f}",
                             "drive_hours": "{:.1f}", "cost": "{:,.0f}"}))
    st.subheader("Stop sequence")
    stops = plan.stops.merge(plan.routes[["route", "vehicle"]], on="route")
    ui.table(stops[["vehicle", "sequence", "name", "deliver_units", "km_from_depot_along_route"]]
             .rename(columns={"deliver_units": "units", "km_from_depot_along_route": "km along route"})
             .round(1))
    ui.download("Download route plan (CSV)", stops.to_csv(index=False).encode(), "route_plan.csv", "text/csv")
