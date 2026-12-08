"""Page 3 - Expected stock for the coming days."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from scm_engine import inventory

from . import ui


def render(ctx):
    fr, recs, s = ctx["fr"], ctx["recs"], ctx["s"]
    st.title("Expected Stock - Upcoming Days")
    st.caption("How many units will be left each day, and when to order so you do not run out.")

    c = st.columns(2)
    store = c[0].selectbox("Store", sorted(fr.pairs["store"].unique().tolist()))
    item = c[1].selectbox("Item", sorted(fr.pairs[fr.pairs.store == store]["item"].unique().tolist()))
    base = recs[(recs.store == store) & (recs.item == item)]
    row = base.iloc[0] if len(base) else None
    d_stock = 0.0 if row is None or pd.isna(row["current_stock"]) else float(row["current_stock"])

    c = st.columns(4)
    stock = c[0].number_input("Current stock (units)", 0.0, 1e7, d_stock, 10.0)
    on_order = c[1].number_input("Already on order (units)", 0.0, 1e7, 0.0, 10.0)
    lead = c[2].number_input("Lead time (days)", 1, 60, int(s["lead_default"]))
    service = c[3].select_slider("Service level", [0.80, 0.85, 0.90, 0.95, 0.975, 0.99], s["service_default"],
                                 format_func=lambda x: f"{x:.1%}".replace(".0%", "%"))

    params = pd.DataFrame({"store": [store], "item": [item], "current_stock": [stock], "on_order": [on_order],
                           "lead_time_days": [lead], "service_level": [service]})
    r = inventory.recommend(fr, params, demand_multiplier=s["demand_mult"], cover_days=s["cover_days"],
                            overstock_days=s["overstock_days"]).iloc[0]
    demand = fr.values[fr.index_of(store, item)] * s["demand_mult"]
    sim = inventory.simulate_policy(demand, fr.dates, stock=stock, on_order=on_order, lead_time=int(lead),
                                    reorder_point=r["estimated_reorder_point"], order_up_to=r["order_up_to_level"])

    k = st.columns(5)
    k[0].metric("Status", r["status"].replace("_", " ").title())
    k[1].metric("Days of cover", "inf" if np.isinf(r["days_of_cover"]) else f"{r['days_of_cover']:.1f}")
    so = r["expected_stockout_date"]
    k[2].metric("Runs out (if no order)", "beyond horizon" if pd.isna(so) else f"{so:%d %b %Y}")
    ob = r["order_by_date"]
    k[3].metric("Order by", "-" if pd.isna(ob) else ("NOW" if ob <= fr.last_history_date else f"{ob:%d %b %Y}"))
    k[4].metric("Order now", f"{r['recommended_order_qty']:,.0f} units")

    fig = go.Figure()
    fig.add_scatter(x=sim["date"], y=sim["no_reorder"], name="If we never reorder", line=dict(color="#d62728", dash="dash"))
    fig.add_scatter(x=sim["date"], y=sim["with_policy"], name="With reorder policy", line=dict(color="#1f77b4", width=3))
    fig.add_hline(y=r["estimated_reorder_point"], line_dash="dot", line_color="#ff7f0e",
                  annotation_text=f"Reorder point {r['estimated_reorder_point']:.0f}", annotation_position="top left")
    fig.add_hline(y=r["estimated_safety_stock"], line_dash="dot", line_color="#7f7f7f",
                  annotation_text=f"Safety stock {r['estimated_safety_stock']:.0f}", annotation_position="bottom left")
    placed = sim[sim["order_placed"] > 0]
    fig.add_scatter(x=placed["date"], y=placed["with_policy"], mode="markers", name="Order placed",
                    marker=dict(size=11, symbol="triangle-up", color="#2ca02c"),
                    text=[f"{q:,.0f} units" for q in placed["order_placed"]], hovertemplate="%{text}")
    arrived = sim[sim["receipts"] > 0]
    fig.add_scatter(x=arrived["date"], y=arrived["with_policy"], mode="markers", name="Delivery received",
                    marker=dict(size=11, symbol="diamond", color="#9467bd"),
                    text=[f"{q:,.0f} units" for q in arrived["receipts"]], hovertemplate="%{text}")
    fig.update_yaxes(title="Units in stock", rangemode="tozero")
    ui.show(ui.style_fig(fig, 430, "Projected stock level"))

    lost_no = sim["no_reorder_lost_units"].sum()
    lost_pol = sim["with_policy_lost_units"].sum()
    st.markdown(f"**Reading the chart:** without any new order about **{lost_no:,.0f} units** of demand cannot be served "
                f"within {fr.horizon} days; following the reorder policy this drops to **{lost_pol:,.0f} units**. "
                f"Orders placed in the plan: {int((sim['order_placed'] > 0).sum())}.")

    with st.expander("Day-by-day table"):
        t = sim.copy()
        t["date"] = t["date"].dt.strftime("%a %d %b")
        t = t[["date", "forecast_demand", "no_reorder", "with_policy", "receipts", "order_placed"]].round(1)
        t.columns = ["Date", "Forecast demand", "Stock (no reorder)", "Stock (policy)", "Delivery in", "Order placed"]
        ui.table(t)
        ui.download("Download projection (CSV)", t.to_csv(index=False).encode(), f"stock_projection_s{store}_i{item}.csv", "text/csv")

    st.subheader("Items running out soonest")
    soon = recs[recs["days_to_stockout"].notna()].sort_values("days_to_stockout").head(15)
    if soon.empty:
        st.success("No item is projected to run out within the horizon.")
    else:
        cols = ["store", "item", "current_stock", "days_to_stockout", "expected_stockout_date", "order_by_date",
                "recommended_order_qty", "status"]
        ui.table(ui.status_style(ui.present(soon[cols], fr.last_history_date)).format({"current_stock": "{:,.0f}", "days_to_stockout": "{:.0f}",
                                                    "recommended_order_qty": "{:,.0f}"}))
