"""Checks that the Stage 8 engine reproduces Stage 7 and behaves sensibly."""
import numpy as np
import pandas as pd
import pytest

from scm_engine import config, data, erp, inventory, routing


# ------------------------------------------------------------------ forecasting
def test_forecast_matches_stage7_csv(fr30):
    """Vectorised forecasts must equal the Stage 7 one-pair-at-a-time forecasts."""
    ref = pd.read_csv(config.STAGE_OUT / "demand_forecast_30d.csv", parse_dates=["date"])
    mine = fr30.long()
    merged = ref.merge(mine, on=["date", "store", "item"], suffixes=("_s7", "_s8"))
    assert len(merged) == len(ref) == 15000
    assert np.abs(merged["forecast_sales_s7"] - merged["forecast_sales_s8"]).max() < 1e-3


def test_forecast_shape_and_bounds(fr30):
    assert fr30.n_pairs == 500 and fr30.horizon == 30
    assert (fr30.values >= 0).all()
    assert (fr30.lower <= fr30.values + 1e-9).all() and (fr30.upper >= fr30.values - 1e-9).all()
    assert fr30.dates[0] == fr30.last_history_date + pd.Timedelta(days=1)


# ------------------------------------------------------------------- inventory
def test_inventory_matches_stage7(fr30):
    ref = pd.read_csv(config.STAGE_OUT / "inventory_recommendations.csv")
    params = pd.read_csv(config.STAGE_OUT / "inventory_parameters_template.csv")
    params["current_stock"] = 100.0
    mine = inventory.recommend(fr30, params, cover_days=0)
    m = ref.merge(mine, on=["store", "item"], suffixes=("_s7", "_s8"))
    assert len(m) == 500
    assert np.abs(m["estimated_safety_stock_s7"] - m["estimated_safety_stock_s8"]).max() < 1e-3
    assert np.abs(m["estimated_reorder_point_s7"] - m["estimated_reorder_point_s8"]).max() < 1e-3


def test_status_logic_and_order_qty(fr30):
    base = pd.DataFrame({"store": [1, 1, 1, 1, 1], "item": [1, 2, 3, 4, 5],
                         "current_stock": [0, np.nan, 10_000, 0, 0],
                         "lead_time_days": 7, "service_level": 0.95})
    r = inventory.recommend(fr30, base, cover_days=0).set_index("item")
    assert r.loc[1, "status"] == "STOCKOUT_RISK"
    assert r.loc[2, "status"] == "CONFIGURE_CURRENT_STOCK" and np.isnan(r.loc[2, "recommended_order_qty"])
    assert r.loc[3, "status"] == "OVERSTOCK" and r.loc[3, "recommended_order_qty"] == 0
    assert r.loc[1, "recommended_order_qty"] == round(r.loc[1, "estimated_reorder_point"])


def test_on_order_reduces_order_qty(fr30):
    p = pd.DataFrame({"store": [1], "item": [1], "current_stock": [10.0], "on_order": [0.0],
                      "lead_time_days": 7, "service_level": 0.95})
    q0 = inventory.recommend(fr30, p)["recommended_order_qty"].iloc[0]
    p["on_order"] = 5.0
    q1 = inventory.recommend(fr30, p)["recommended_order_qty"].iloc[0]
    assert q0 - q1 == pytest.approx(5.0, abs=1.0)


def test_higher_service_level_needs_more_safety_stock(fr30):
    p = pd.DataFrame({"store": [1, 1], "item": [1, 1], "current_stock": [50.0, 50.0],
                      "lead_time_days": 7, "service_level": [0.90, 0.99]})
    p = p.iloc[[0]].copy()
    lo = inventory.recommend(fr30, p)["estimated_safety_stock"].iloc[0]
    p["service_level"] = 0.99
    hi = inventory.recommend(fr30, p)["estimated_safety_stock"].iloc[0]
    assert hi > lo > 0


def test_demand_multiplier_scales_lead_demand(fr30):
    p = pd.DataFrame({"store": [2], "item": [5], "current_stock": [40.0], "lead_time_days": 7, "service_level": 0.95})
    a = inventory.recommend(fr30, p)["forecast_demand_during_lead_time"].iloc[0]
    b = inventory.recommend(fr30, p, demand_multiplier=1.5)["forecast_demand_during_lead_time"].iloc[0]
    assert b == pytest.approx(1.5 * a)


def test_simulation_conserves_stock(fr30):
    i = fr30.index_of(1, 1)
    d = fr30.values[i]
    sim = inventory.simulate_policy(d, fr30.dates, stock=50, on_order=0, lead_time=7,
                                    reorder_point=60, order_up_to=120)
    # stock_end = start + receipts - sold ; sold = demand - lost
    sold = sim["forecast_demand"] - sim["with_policy_lost_units"]
    expected = 50 + sim["receipts"].cumsum() - sold.cumsum()
    assert np.allclose(sim["with_policy"], expected)
    assert (sim["with_policy"] >= -1e-9).all() and (sim["no_reorder"] >= -1e-9).all()
    assert sim["with_policy_lost_units"].sum() <= sim["no_reorder_lost_units"].sum() + 1e-9


# --------------------------------------------------------------------- routing
@pytest.fixture()
def stores():
    s = data.load_store_locations()
    depot = s[s.store == 0].iloc[0].to_dict()
    st = s[s.store != 0].copy()
    st["demand"] = [900, 1200, 700, 1500, 400, 800, 1100, 600, 1000, 300]
    return depot, st


def test_routes_respect_capacity_and_serve_everyone(stores):
    depot, st = stores
    plan = routing.plan_routes(depot, st, vehicles=4, capacity=3000)
    assert (plan.routes["load_units"] <= 3000 + 1e-6).all()
    served = plan.stops.groupby("store")["deliver_units"].sum()
    for r in st.itertuples():
        assert served[r.store] == pytest.approx(r.demand)
    assert plan.total_km <= plan.direct_km + 1e-6
    assert plan.savings_pct >= 0


def test_oversize_store_is_split(stores):
    depot, st = stores
    plan = routing.plan_routes(depot, st, vehicles=10, capacity=1000)
    assert any("split" in w for w in plan.warnings)
    assert (plan.routes["load_units"] <= 1000 + 1e-6).all()


def test_not_enough_vehicles_is_reported(stores):
    depot, st = stores
    plan = routing.plan_routes(depot, st, vehicles=1, capacity=2000)
    assert plan.vehicles_needed > 1
    assert (~plan.routes["assigned"]).any() and plan.warnings


def test_two_opt_never_makes_route_worse():
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(12.9, 13.1, 9), rng.uniform(77.4, 77.7, 9)
    dist = routing.haversine_matrix(lat, lon)
    route = list(range(1, 9))
    better = routing._two_opt(route, dist)
    assert routing._route_length(better, dist) <= routing._route_length(route, dist) + 1e-9


# ------------------------------------------------------------------------- ERP
def test_mapping_and_validation(fr30):
    erp_export = pd.DataFrame({"Location": [1, 1, 2, 2, 99], "SKU": [1, 1, 3, 4, 1],
                               "OnHand": [10, 12, -5, "x", 7], "Service": [95, 95, 99, 0.2, 95]})
    mapping = erp.suggest_mapping(erp_export.columns)
    assert mapping["store"] == "Location" and mapping["item"] == "SKU" and mapping["current_stock"] == "OnHand"
    clean, issues = erp.validate_inventory(erp.apply_mapping(erp_export, mapping), fr30.pairs)
    assert len(issues) >= 3
    assert not clean.duplicated(["store", "item"]).any()
    assert (clean["current_stock"].dropna() >= 0).all()
    assert clean["service_level"].between(0.5, 1).all()
    assert 99 not in clean["store"].tolist()


def test_missing_required_column_raises():
    with pytest.raises(ValueError):
        erp.validate_inventory(pd.DataFrame({"store": [1], "item": [1]}))


def test_payload_is_json_serialisable(fr30):
    p = pd.DataFrame({"store": [1], "item": [1], "current_stock": [40.0], "lead_time_days": 7, "service_level": 0.95})
    recs = inventory.recommend(fr30, p)
    payload = erp.recommendations_payload(recs, {"horizon_days": 30})
    import json
    json.loads(erp.to_json_bytes(payload))
    assert payload["count"] == 1
