"""Page 1 - Executive overview."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from scm_engine import config
from scm_engine.inventory import STATUS_COLORS, STATUS_ORDER

from . import ui


def render(ctx):
    fr, hist, recs, s = ctx["fr"], ctx["hist"], ctx["recs"], ctx["s"]
    h = fr.horizon
    st.title("Supply Chain Overview")
    st.caption(f"Forecast for the next **{h} days** ({fr.dates[0]:%d %b %Y} - {fr.dates[-1]:%d %b %Y}) "
               f"for {fr.n_pairs} store-item combinations. Latest sales in the data: {fr.last_history_date:%d %b %Y}.")

    total = fr.values.sum() * s["demand_mult"]
    last_h = hist[hist["date"] > fr.last_history_date - pd.Timedelta(days=h)]["sales"].sum()
    delta = 100 * (total - last_h) / last_h if last_h else 0

    mae = r2 = None
    if config.MODEL_EVAL_CSV.exists():
        ev = pd.read_csv(config.MODEL_EVAL_CSV)
        row = ev[(ev["Split"] == "Test_2017") & (ev["Model"] == "XGBoost")]
        if not row.empty:
            mae, r2 = float(row["MAE"].iloc[0]), float(row["R2"].iloc[0])

    n_risk = int((recs["status"] == "STOCKOUT_RISK").sum())
    n_reorder = int((recs["status"] == "REORDER").sum())
    n_over = int((recs["status"] == "OVERSTOCK").sum())

    c = st.columns(5)
    c[0].metric(f"Forecast demand ({h} d)", f"{total:,.0f} units", f"{delta:+.1f}% vs previous {h} d")
    c[1].metric("Average per day", f"{total / h:,.0f} units")
    c[2].metric("Stock-out risk", n_risk, help="Items that will run out before a new order can arrive")
    c[3].metric("Reorder now", n_reorder)
    c[4].metric("Overstock", n_over)
    if mae is not None:
        st.caption(f"Model accuracy on held-out 2017 data: MAE {mae:.2f} units per store-item-day, R² {r2:.3f}.")

    st.caption(f"Stock source: {st.session_state.get('inv_source', 'n/a')}")

    # ---- demand curve
    actual = hist.groupby("date")["sales"].sum().tail(90)
    daily = fr.daily_total()
    fig = go.Figure()
    fig.add_scatter(x=actual.index, y=actual.values, name="Actual sales (all stores)", line=dict(color="#1f77b4"))
    fig.add_scatter(x=daily["date"], y=daily["forecast_sales"] * s["demand_mult"], name="Forecast",
                    line=dict(color="#ff7f0e", dash="dash"))
    ui.show(ui.style_fig(fig, 360, "Total daily demand - last 90 days and forecast"))

    left, right = st.columns(2)
    with left:
        by_store = pd.DataFrame({"store": fr.pairs["store"], "units": fr.values.sum(axis=1) * s["demand_mult"]})
        by_store = by_store.groupby("store", as_index=False)["units"].sum()
        f2 = px.bar(by_store, x=by_store["store"].astype(str), y="units", labels={"x": "Store", "units": "Units"})
        f2.update_traces(marker_color="#1f77b4")
        ui.show(ui.style_fig(f2, 320, f"Forecast demand by store ({h} days)"))
    with right:
        by_item = pd.DataFrame({"item": fr.pairs["item"], "units": fr.values.sum(axis=1) * s["demand_mult"]})
        top = by_item.groupby("item", as_index=False)["units"].sum().nlargest(10, "units")
        f3 = px.bar(top, x="units", y=top["item"].astype(str), orientation="h", labels={"y": "Item", "units": "Units"})
        f3.update_traces(marker_color="#2ca02c")
        f3.update_yaxes(autorange="reversed")
        ui.show(ui.style_fig(f3, 320, f"Top 10 items by forecast demand ({h} days)"))

    left, right = st.columns([1, 2])
    with left:
        counts = recs["status"].value_counts().reindex(STATUS_ORDER).dropna().reset_index()
        counts.columns = ["status", "count"]
        f4 = px.pie(counts, names="status", values="count", hole=0.5, color="status",
                    color_discrete_map=STATUS_COLORS)
        f4.update_traces(textinfo="value")
        ui.show(ui.style_fig(f4, 320, "Stock status of all items"))
    with right:
        st.subheader("Most urgent items")
        urgent = recs[recs["status"].isin(["STOCKOUT_RISK", "REORDER"])].sort_values(
            ["days_to_stockout", "days_of_cover"]).head(12)
        cols = ["store", "item", "current_stock", "days_of_cover", "expected_stockout_date",
                "recommended_order_qty", "status"]
        if urgent.empty:
            st.success("No item needs attention with the current stock table.")
        else:
            ui.table(ui.status_style(ui.present(urgent[cols], fr.last_history_date)).format({"days_of_cover": "{:.1f}", "current_stock": "{:,.0f}",
                                                         "recommended_order_qty": "{:,.0f}"}))
