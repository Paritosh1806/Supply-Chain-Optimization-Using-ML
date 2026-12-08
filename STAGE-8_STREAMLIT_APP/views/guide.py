"""Page 8 - How the model works, with a live worked example (for the evaluator)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from scm_engine import config, forecasting, inventory

from . import state, ui


def render(ctx):
    fr, hist, s = ctx["fr"], ctx["hist"], ctx["s"]
    st.title("How It Works - Worked Example")
    st.caption("Follow one store-item from raw sales to a purchase-order decision. Every number below is "
               "computed live from the trained model.")

    c = st.columns(3)
    store = c[0].selectbox("Store", sorted(fr.pairs["store"].unique().tolist()), key="g_store")
    item = c[1].selectbox("Item", sorted(fr.pairs["item"].unique().tolist()), key="g_item")
    stock = c[2].number_input("Current stock (units)", 0.0, 1e6, 60.0, 5.0, key="g_stock")

    series = hist[(hist.store == store) & (hist.item == item)].sort_values("date")
    last30 = series["sales"].tail(30).to_numpy(dtype=float)
    i = fr.index_of(store, item)
    model = state.get_model()

    # ---------------------------------------------------------------- pipeline
    st.header("The big picture")
    st.graphviz_chart("""
    digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eaf2fb", fontname="Helvetica"];
      A [label="Daily sales\\nhistory"]; B [label="Feature\\nengineering\\n(lags, rolling means,\\ncalendar)"];
      C [label="XGBoost\\nregressor"]; D [label="30-day\\ndemand forecast"];
      E [label="Safety stock\\nReorder point"]; F [label="Order quantity\\n& expected stock"]; G [label="Delivery\\nroutes"];
      A -> B -> C -> D -> E -> F -> G; }
    """)

    # ---------------------------------------------------------------- step 1
    st.header("Step 1 - History")
    st.write(f"Store **{store}**, item **{item}** sold the following units on each of the last 10 days:")
    last10 = series.tail(10).copy()
    last10["weekday"] = last10["date"].dt.strftime("%a")
    ui.table(last10[["date", "weekday", "sales"]].assign(date=last10["date"].dt.strftime("%d %b %Y")))

    # ---------------------------------------------------------------- step 2
    st.header("Step 2 - Turn history into features for tomorrow")
    day1 = fr.dates[0]
    row = forecasting.feature_row_for_day(last30, store, item, day1)
    explain = {
        "store": "Which store (one-hot encoded for the model)", "item": "Which product (one-hot encoded)",
        "year": "Calendar year", "month": "Month (seasonality)", "day": "Day of month",
        "day_of_week": "0 = Monday ... 6 = Sunday", "day_of_year": "1 - 366", "week_of_year": "ISO week number",
        "is_weekend": "1 if Saturday/Sunday",
        "lag_1": "Sales yesterday", "lag_7": "Sales exactly one week before the forecast day",
        "lag_30": "Sales 30 days before the forecast day",
        "rolling_mean_7": "Average of the last 7 days", "rolling_mean_14": "Average of the last 14 days",
        "rolling_mean_30": "Average of the last 30 days",
    }
    feat = pd.DataFrame({"Feature": list(row), "Value": [round(v, 2) if isinstance(v, float) else v for v in row.values()],
                         "Meaning": [explain[k] for k in row]})
    st.write(f"Features for **{day1:%A %d %B %Y}** (the first forecast day):")
    ui.table(feat)

    # ---------------------------------------------------------------- step 3
    st.header("Step 3 - The model predicts demand")
    X = pd.DataFrame([row])[config.FEATURES]
    pred = float(np.clip(model.predict(X)[0], 0, None))
    reg = model.named_steps["regressor"]
    st.write(f"The pipeline one-hot encodes store and item, then passes everything to **XGBoost** - "
             f"{reg.get_params()['n_estimators']} small decision trees added together, each correcting the "
             f"mistakes of the previous ones (learning rate {reg.get_params()['learning_rate']}, max depth "
             f"{reg.get_params()['max_depth']}).")
    st.success(f"Prediction for {day1:%d %b}: **{pred:.2f} units**  (dashboard forecast: {fr.values[i, 0]:.2f})")

    # ---------------------------------------------------------------- step 4
    st.header("Step 4 - Predict the next 30 days (recursion)")
    st.write("A model that looks at *yesterday's sales* needs yesterday's value. For day 2 yesterday is "
             "unknown, so the **day-1 forecast is fed back in as if it were real**. This repeats day by day.")
    day2_hist = np.append(last30, fr.values[i, 0])
    row2 = forecasting.feature_row_for_day(day2_hist, store, item, fr.dates[1])
    st.write(f"For {fr.dates[1]:%d %b}: `lag_1` = {row2['lag_1']:.2f} (the day-1 forecast), "
             f"`rolling_mean_7` = {row2['rolling_mean_7']:.2f}.")
    ser = fr.series(store, item)
    fig = go.Figure()
    fig.add_scatter(x=series["date"].tail(30), y=series["sales"].tail(30), name="Actual (last 30 days)")
    fig.add_scatter(x=ser["date"], y=ser["forecast_sales"], name="Forecast", line=dict(dash="dash"))
    ui.show(ui.style_fig(fig, 320))

    # ---------------------------------------------------------------- step 5
    st.header("Step 5 - Inventory decision")
    p = pd.DataFrame({"store": [store], "item": [item], "current_stock": [stock], "on_order": [0.0],
                      "lead_time_days": [s["lead_default"]], "service_level": [s["service_default"]]})
    r = inventory.recommend(fr, p, demand_multiplier=s["demand_mult"], cover_days=s["cover_days"],
                            overstock_days=s["overstock_days"]).iloc[0]
    lead = int(r["lead_time_days_used"])
    z = inventory.z_value(s["service_default"])
    std = float(np.std(last30, ddof=1))
    st.markdown(f"Assumptions: lead time **{lead} days**, service level **{s['service_default']:.1%}**, "
                f"stock on hand **{stock:,.0f}**.")
    steps = pd.DataFrame([
        ["1. Demand during lead time", f"sum of the next {lead} forecast days", f"{r['forecast_demand_during_lead_time']:.1f}"],
        ["2. z-value", f"normal quantile of {s['service_default']:.1%}", f"{z:.3f}"],
        ["3. Sales variability", "std. deviation of the last 30 days", f"{std:.2f}"],
        ["4. Safety stock", f"z × std × √{lead} = {z:.3f} × {std:.2f} × {np.sqrt(lead):.2f}", f"{r['estimated_safety_stock']:.1f}"],
        ["5. Reorder point", "demand during lead time + safety stock", f"{r['estimated_reorder_point']:.1f}"],
        ["6. Order-up-to level", f"reorder point + {s['cover_days']} days × {r['avg_daily_forecast']:.1f}/day", f"{r['order_up_to_level']:.1f}"],
        ["7. Order quantity", f"max(0, {r['order_up_to_level']:.1f} − {stock:,.0f})", f"{r['recommended_order_qty']:.0f}"],
    ], columns=["Step", "Calculation", "Result"])
    ui.table(steps)
    st.latex(r"\text{Safety stock}=z\cdot\sigma\cdot\sqrt{L},\qquad \text{ROP}=\sum_{t=1}^{L}\hat d_t+\text{Safety stock}")
    color = inventory.STATUS_COLORS[r["status"]]
    st.markdown(f"**Decision:** <span style='background:{color};color:white;padding:3px 10px;border-radius:6px'>"
                f"{r['status']}</span> - {inventory.STATUS_HELP[r['status']]}", unsafe_allow_html=True)
    if not pd.isna(r["expected_stockout_date"]):
        st.write(f"With no new order the stock reaches zero around **{r['expected_stockout_date']:%d %b %Y}**; "
                 f"because delivery takes {lead} days the order should be placed by **{r['order_by_date']:%d %b %Y}**.")

    # ---------------------------------------------------------------- step 6
    st.header("Step 6 - Delivery planning")
    st.write("Stores that need stock are grouped into truck routes with the **Clarke-Wright savings** method "
             "(start with one trip per store, merge trips whenever that saves distance and the truck is not full), "
             "then **2-opt** swaps remove crossings inside each route. See the *Route Optimization* page.")

    with st.expander("Evaluation metrics explained with numbers"):
        if config.MODEL_EVAL_CSV.exists():
            ev = pd.read_csv(config.MODEL_EVAL_CSV)
            t = ev[(ev.Split == "Test_2017") & (ev.Model == "XGBoost")].iloc[0]
            st.write(f"On 2017 data (never used for training or tuning): MAE = {t['MAE']:.2f}, RMSE = {t['RMSE']:.2f}, "
                     f"R² = {t['R2']:.3f}. With an average of about 52 units per store-item-day, an MAE of "
                     f"{t['MAE']:.1f} is roughly {100 * t['MAE'] / 52.25:.0f}% of typical daily sales.")
    with st.expander("Glossary"):
        st.markdown("""
- **Lead time** - days between ordering and receiving goods.
- **Service level** - chance of not running out during the lead time (95 % → z = 1.645).
- **Safety stock** - extra units held to absorb demand surprises.
- **Reorder point (ROP)** - stock level at which a new order should be placed.
- **Days of cover** - current stock ÷ average daily demand.
- **Lag feature** - a past sales value used as input (lag_7 = sales 7 days ago).
- **Recursive forecast** - each predicted day is reused as input for the next.
- **Savings algorithm** - route-building heuristic that merges two trips when `d(depot,A)+d(depot,B)-d(A,B)` is large.
        """)
