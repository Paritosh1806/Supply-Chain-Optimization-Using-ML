from fastapi.testclient import TestClient

import api


def client():
    return TestClient(api.app)


def test_health():
    r = client().get("/health")
    assert r.status_code == 200 and r.json()["store_item_pairs"] == 500


def test_forecast_endpoint():
    r = client().get("/forecast/1/1", params={"horizon_days": 7})
    assert r.status_code == 200 and len(r.json()["forecast"]) == 7
    assert client().get("/forecast/99/1").status_code == 404


def test_inventory_endpoint():
    body = {"horizon_days": 14, "items": [
        {"store": 1, "item": 1, "current_stock": 20, "lead_time_days": 5, "service_level": 0.95},
        {"store": 1, "item": 2, "current_stock": None}]}
    r = client().post("/inventory/recommendations", json=body)
    assert r.status_code == 200
    items = {(i["store"], i["item"]): i for i in r.json()["items"]}
    assert items[(1, 1)]["status"] in {"STOCKOUT_RISK", "REORDER", "STOCK_OK", "OVERSTOCK"}
    assert items[(1, 2)]["status"] == "CONFIGURE_CURRENT_STOCK"


def test_route_endpoint():
    body = {"depot": {"lat": 12.98, "lon": 77.55}, "vehicles": 2, "capacity": 1000,
            "stops": [{"store": 1, "lat": 12.93, "lon": 77.62, "demand": 600},
                      {"store": 2, "lat": 13.03, "lon": 77.59, "demand": 500},
                      {"store": 3, "lat": 12.91, "lon": 77.58, "demand": 300}]}
    r = client().post("/routes/plan", json=body)
    assert r.status_code == 200
    j = r.json()
    assert sum(len(x["stops"]) for x in j["routes"]) == 3 and j["total_km"] <= j["direct_km"]


def test_api_key_enforced(monkeypatch):
    monkeypatch.setenv("SCM_API_KEY", "secret")
    assert client().get("/forecast/1/1").status_code == 401
    assert client().get("/forecast/1/1", headers={"X-API-Key": "secret"}).status_code == 200
