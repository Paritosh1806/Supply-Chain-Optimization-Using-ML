"""Page 4 - Inventory optimiser (stock input, recommendations, what-if)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from scm_engine import erp, inventory
from scm_engine.inventory import STATUS_HELP, STATUS_ORDER

from . import state, ui


def _stock_input_tab(ctx):
    fr, s = ctx["fr"], ctx["s"]
    st.markdown(f"**Current source:** {st.session_state.get('inv_source')}")
    for note in st.session_state.get("inv_notes", []):
        (st.success if note.startswith("Loaded") else st.warning)(note)
    mode = st.radio("How do you want to provide current stock?",
                    ["Demo stock", "Upload ERP export (CSV / Excel / JSON)", "Edit in a table"], horizontal=True)

    if mode == "Demo stock":
        st.caption("The Kaggle dataset has sales only - no stock levels. Demo stock is random (2-45 days of cover) "
                   "so that every screen has something to show.")
        seed = st.number_input("Random seed", 0, 9999, 42)
        if ui.button("Generate demo stock"):
            st.session_state["inv_notes"] = []
            state.set_inventory(inventory.demo_stock(fr, int(seed), s["lead_default"], s["service_default"]),
                                f"Demo stock (seed {int(seed)})")
            st.rerun()

    elif mode.startswith("Upload"):
        up = st.file_uploader("ERP stock export", type=["csv", "xlsx", "xls", "json"])
        st.caption("Any column names are fine - you map them below. Required: store, item, current stock. "
                   "Optional: on order, lead time, service level.")
        if up is not None:
            try:
                raw = erp.read_table(up, up.name)
            except Exception as exc:                      # noqa: BLE001 - shown to the user
                st.error(f"Could not read the file: {exc}")
                return
            st.write(f"Read **{len(raw):,} rows**, columns: {', '.join(map(str, raw.columns))}")
            guess = erp.suggest_mapping(raw.columns)
            options = ["(none)"] + [str(c) for c in raw.columns]
            cols = st.columns(3)
            mapping = {}
            labels = {"store": "Store / location *", "item": "Item / SKU *", "current_stock": "Units on hand *",
                      "on_order": "Units on order", "lead_time_days": "Lead time (days)", "service_level": "Service level"}
            for i, fld in enumerate(erp.ALL_FIELDS):
                default = options.index(str(guess[fld])) if guess[fld] is not None else 0
                choice = cols[i % 3].selectbox(labels[fld], options, index=default, key=f"map_{fld}")
                mapping[fld] = None if choice == "(none)" else raw.columns[options.index(choice) - 1]
            if ui.button("Validate and use this data", type="primary"):
                if not all(mapping[f] for f in erp.REQUIRED_FIELDS):
                    st.error("Map the three required fields (store, item, units on hand).")
                else:
                    try:
                        clean, issues = erp.validate_inventory(erp.apply_mapping(raw, mapping), fr.pairs,
                                                               s["lead_default"], s["service_default"])
                    except ValueError as exc:
                        st.error(str(exc))
                        return
                    allpairs = fr.pairs.merge(clean, on=["store", "item"], how="left")
                    allpairs["on_order"] = allpairs["on_order"].fillna(0.0)
                    allpairs["lead_time_days"] = allpairs["lead_time_days"].fillna(s["lead_default"])
                    allpairs["service_level"] = allpairs["service_level"].fillna(s["service_default"])
                    state.set_inventory(allpairs, f"Uploaded file: {up.name} ({len(clean)} rows matched)")
                    st.session_state["inv_notes"] = issues + [
                        f"Loaded {len(clean):,} stock lines. Items missing from the file show as CONFIGURE_CURRENT_STOCK."]
                    st.rerun()

    else:
        inv = ctx["inv"]
        st.caption("Edit values, then press **Apply changes**.")
        sub = st.multiselect("Show stores", sorted(inv["store"].unique().tolist()), default=[1])
        view = inv[inv["store"].isin(sub)] if sub else inv.head(0)
        ver = st.session_state.get("inv_version", 0)
        with st.form(f"edit_form_{ver}"):
            edited = st.data_editor(
                view, hide_index=True, key=f"inv_editor_{ver}", disabled=["store", "item"],
                column_config={
                    "current_stock": st.column_config.NumberColumn("Current stock", min_value=0.0, format="%.0f"),
                    "on_order": st.column_config.NumberColumn("On order", min_value=0.0, format="%.0f"),
                    "lead_time_days": st.column_config.NumberColumn("Lead time (days)", min_value=1, max_value=60),
                    "service_level": st.column_config.NumberColumn("Service level", min_value=0.51, max_value=0.999, format="%.3f"),
                }, **ui.stretch())
            submitted = st.form_submit_button("Apply changes", type="primary")
        if submitted:
            new = inv.set_index(["store", "item"])
            upd = edited.set_index(["store", "item"])
            new.update(upd)
            st.session_state["inv_notes"] = []
            state.set_inventory(new.reset_index(), "Edited in the app")
            st.rerun()

    with st.expander("Rows currently in use"):
        ui.table(ctx["inv"], height=260)


def _recs_tab(ctx):
    recs, s, fr = ctx["recs"], ctx["s"], ctx["fr"]
    with st.expander("Optional: economic order quantity (needs cost inputs)"):
        st.caption("The dataset has no costs. These values are *assumptions* - replace them with your own.")
        c = st.columns(3)
        unit = c[0].number_input("Unit cost", 0.0, 1e6, 0.0, 1.0)
        ordc = c[1].number_input("Cost per order", 0.0, 1e6, 0.0, 10.0)
        hold = c[2].number_input("Holding cost (% of unit cost / year)", 0.0, 100.0, 0.0, 1.0) / 100
        if unit and ordc and hold:
            recs = state.compute_recs(fr, ctx["inv"], s, order_cost=ordc, unit_cost=unit, holding_rate=hold)

    k = st.columns(5)
    for col, stt in zip(k, STATUS_ORDER):
        col.metric(stt.replace("_", " ").title(), int((recs["status"] == stt).sum()), help=STATUS_HELP[stt])

    f = st.columns([2, 2, 2])
    stat = f[0].multiselect("Status", STATUS_ORDER, default=["STOCKOUT_RISK", "REORDER"])
    stores = f[1].multiselect("Store", sorted(recs["store"].unique().tolist()))
    items = f[2].multiselect("Item", sorted(recs["item"].unique().tolist()))
    view = recs
    if stat:
        view = view[view["status"].isin(stat)]
    if stores:
        view = view[view["store"].isin(stores)]
    if items:
        view = view[view["item"].isin(items)]

    show_cols = ["store", "item", "current_stock", "on_order", "avg_daily_forecast", "days_of_cover",
                 "estimated_safety_stock", "estimated_reorder_point", "recommended_order_qty",
                 "expected_stockout_date", "order_by_date", "status"]
    if "eoq_units" in view:
        show_cols.insert(-1, "eoq_units")
    fmt = {c: "{:,.0f}" for c in ["current_stock", "on_order", "estimated_safety_stock", "estimated_reorder_point",
                                 "recommended_order_qty", "eoq_units"] if c in show_cols}
    fmt.update({"avg_daily_forecast": "{:.1f}", "days_of_cover": "{:.1f}"})
    st.write(f"**{len(view):,}** of {len(recs):,} items shown - "
             f"total recommended order: **{view['recommended_order_qty'].sum():,.0f} units**")
    ui.table(ui.status_style(ui.present(view[show_cols], fr.last_history_date)).format(fmt), height=420)

    d = st.columns(3)
    with d[0]:
        ui.download("Download table (CSV)", erp.to_csv_bytes(view), "inventory_recommendations.csv", "text/csv")
    with d[1]:
        payload = erp.recommendations_payload(view, {"horizon_days": fr.horizon, "cover_days": s["cover_days"],
                                                     "demand_multiplier": s["demand_mult"]})
        ui.download("Download JSON for ERP", erp.to_json_bytes(payload), "inventory_recommendations.json", "application/json")
    with d[2]:
        po = view[view["recommended_order_qty"] > 0][["store", "item", "recommended_order_qty", "order_by_date"]]
        ui.download("Download purchase-order lines", erp.to_csv_bytes(po), "purchase_order_lines.csv", "text/csv")


def _whatif_tab(ctx):
    fr, inv, s = ctx["fr"], ctx["inv"], ctx["s"]
    st.caption("How do the service level and demand assumptions change safety stock and order volume? "
               "(all items, current stock table)")
    levels = [0.80, 0.85, 0.90, 0.95, 0.975, 0.99, 0.995]
    rows = []
    for sl in levels:
        p = inv.copy()
        p["service_level"] = sl
        r = inventory.recommend(fr, p, demand_multiplier=s["demand_mult"], cover_days=s["cover_days"],
                                overstock_days=s["overstock_days"])
        rows.append({"service_level": sl, "total_safety_stock": r["estimated_safety_stock"].sum(),
                     "total_order_units": r["recommended_order_qty"].sum(),
                     "items_to_reorder": int(r["status"].isin(["REORDER", "STOCKOUT_RISK"]).sum())})
    df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_scatter(x=df["service_level"] * 100, y=df["total_safety_stock"], mode="lines+markers", name="Total safety stock (units)")
    fig.update_xaxes(title="Service level (%)")
    fig.update_yaxes(title="Units")
    ui.show(ui.style_fig(fig, 330, "Higher service level = more safety stock (diminishing returns)"))
    show = df.copy()
    show["service_level"] = (show["service_level"] * 100).map("{:.1f}%".format)
    show["total_safety_stock"] = show["total_safety_stock"].round(0)
    show["total_order_units"] = show["total_order_units"].round(0)
    ui.table(show.rename(columns={"service_level": "Service level", "total_safety_stock": "Total safety stock",
                                  "total_order_units": "Total order units", "items_to_reorder": "Items to reorder"}))

    st.markdown("**Demand scenario comparison**")
    rows = []
    for name, mult in [("Slow (-20 %)", 0.8), ("Normal", 1.0), ("Promotion (+20 %)", 1.2), ("Peak (+50 %)", 1.5)]:
        r = inventory.recommend(fr, inv, demand_multiplier=mult, cover_days=s["cover_days"], overstock_days=s["overstock_days"])
        rows.append({"Scenario": name, "Forecast demand in lead time": r["forecast_demand_during_lead_time"].sum(),
                     "Order units": r["recommended_order_qty"].sum(),
                     "Stock-out risk": int((r["status"] == "STOCKOUT_RISK").sum()),
                     "Reorder": int((r["status"] == "REORDER").sum()),
                     "Overstock": int((r["status"] == "OVERSTOCK").sum())})
    ui.table(pd.DataFrame(rows).round(0))


def render(ctx):
    st.title("Inventory Optimizer")
    st.caption("Safety stock, reorder point and order quantity for every store-item.")
    t1, t2, t3 = st.tabs(["Recommendations", "Stock data (upload / edit)", "What-if analysis"])
    with t1:
        _recs_tab(ctx)
    with t2:
        _stock_input_tab(ctx)
    with t3:
        _whatif_tab(ctx)
