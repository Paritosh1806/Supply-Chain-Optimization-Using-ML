"""Page 6 - Model performance (Stage 6 results, made interactive)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from scm_engine import config

from . import ui


@st.cache_data(show_spinner="Reading 2017 test predictions...")
def load_predictions() -> pd.DataFrame:
    df = pd.read_csv(config.TEST_PREDICTIONS_CSV, parse_dates=["date"])
    df["error"] = df["actual_sales"] - df["predicted_sales"]
    return df


def _group_feature(name: str) -> str:
    base = name.split("__", 1)[-1]
    if name.startswith("categorical__store"):
        return "store (one-hot)"
    if name.startswith("categorical__item"):
        return "item (one-hot)"
    return base


def render(ctx):
    st.title("Model Performance")
    st.caption("Chronological evaluation from Stage 6: trained on data before 2016, validated on 2016, "
               "tested once on 2017.")
    if not config.MODEL_EVAL_CSV.exists():
        st.error("Run STAGE-6_MODEL_EVALUATION/stage6_evaluation.py first.")
        return
    ev = pd.read_csv(config.MODEL_EVAL_CSV)

    split = st.radio("Dataset", ["Test_2017", "Validation_2016"], horizontal=True,
                     format_func=lambda x: "Final test (2017)" if x == "Test_2017" else "Validation (2016)")
    cur = ev[ev["Split"] == split].set_index("Model")
    cols = st.columns(len(cur))
    for col, (name, row) in zip(cols, cur.iterrows()):
        col.metric(name, f"MAE {row['MAE']:.2f}", f"R² {row['R2']:.3f} | RMSE {row['RMSE']:.2f}", delta_color="off")

    best = cur["MAE"].idxmin()
    base = cur.loc["Seasonal Naive (lag_7)", "MAE"] if "Seasonal Naive (lag_7)" in cur.index else None
    if base and "XGBoost" in cur.index:
        gain = 100 * (base - cur.loc["XGBoost", "MAE"]) / base
        st.success(f"Best model by MAE: **{best}**. XGBoost cuts the average error by **{gain:.0f}%** compared with "
                   "simply repeating last week's sales.")

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for metric, color in [("MAE", "#1f77b4"), ("RMSE", "#ff7f0e")]:
            fig.add_bar(x=cur.index, y=cur[metric], name=metric, marker_color=color)
        fig.update_layout(barmode="group")
        ui.show(ui.style_fig(fig, 320, "Error (lower is better)"))
    with right:
        fig = go.Figure(go.Bar(x=cur.index, y=cur["R2"], marker_color="#2ca02c", text=cur["R2"].round(3), textposition="outside"))
        fig.update_yaxes(range=[max(0, cur["R2"].min() - 0.05), 1])
        ui.show(ui.style_fig(fig, 320, "R² score (closer to 1 is better)"))

    st.subheader("Why do these metrics matter?")
    st.markdown("- **MAE** - on average the forecast is off by this many units per store-item-day.\n"
                "- **RMSE** - like MAE but punishes large misses more.\n"
                "- **R²** - share of the up-and-down movement in sales that the model explains (1.0 = perfect).")

    st.subheader("Actual vs predicted (2017 test data)")
    if not config.TEST_PREDICTIONS_CSV.exists():
        st.info("test_predictions_2017.csv not found.")
        return
    pred = load_predictions()
    c = st.columns(3)
    store = c[0].selectbox("Store", sorted(pred["store"].unique()), key="perf_store")
    item = c[1].selectbox("Item", sorted(pred["item"].unique()), key="perf_item")
    models = c[2].multiselect("Models", sorted(pred["model"].unique()), default=["XGBoost"])
    sel = pred[(pred.store == store) & (pred.item == item) & (pred["model"].isin(models))]
    fig = go.Figure()
    if not sel.empty:
        first = sel[sel["model"] == sel["model"].iloc[0]]
        fig.add_scatter(x=first["date"], y=first["actual_sales"], name="Actual", line=dict(color="#333333"))
        for m, g in sel.groupby("model"):
            fig.add_scatter(x=g["date"], y=g["predicted_sales"], name=f"{m} prediction", opacity=0.85)
    ui.show(ui.style_fig(fig, 360, f"Store {store}, item {item} - 2017"))

    xg = pred[pred["model"] == "XGBoost"]
    left, right = st.columns(2)
    with left:
        g = xg.assign(month=xg["date"].dt.month).groupby("month")["absolute_error"].mean().reset_index()
        f = px.bar(g, x="month", y="absolute_error", labels={"absolute_error": "MAE"})
        f.update_traces(marker_color="#1f77b4")
        ui.show(ui.style_fig(f, 300, "XGBoost error by month (2017)"))
    with right:
        f = px.histogram(xg.sample(min(len(xg), 100000), random_state=1), x="error", nbins=60,
                         labels={"error": "Actual - predicted (units)"})
        f.update_traces(marker_color="#2ca02c")
        ui.show(ui.style_fig(f, 300, "Distribution of XGBoost errors"))

    st.subheader("What the model looks at (feature importance)")
    if config.FEATURE_IMPORTANCE_CSV.exists():
        imp = pd.read_csv(config.FEATURE_IMPORTANCE_CSV)
        imp["Group"] = imp["Feature"].map(_group_feature)
        agg = imp.groupby(["Model", "Group"], as_index=False)["Importance"].sum()
        model_pick = st.selectbox("Model", sorted(agg["Model"].unique()), index=sorted(agg["Model"].unique()).index("XGBoost") if "XGBoost" in agg["Model"].values else 0)
        top = agg[agg["Model"] == model_pick].nlargest(12, "Importance")
        f = px.bar(top, x="Importance", y="Group", orientation="h")
        f.update_yaxes(autorange="reversed")
        f.update_traces(marker_color="#9467bd")
        ui.show(ui.style_fig(f, 380, f"{model_pick}: share of the model's decisions"))
        st.caption("Recent averages and last week's sales dominate: demand today is best explained by demand in the past few days.")
