"""Delivery-route optimisation (capacitated vehicle routing).

Method (simple, explainable, no external solver):
  1. Clarke-Wright *savings* algorithm builds routes: start with one trip per
     store, then repeatedly merge two trips if that saves distance and the
     combined load still fits in one vehicle.
  2. A 2-opt pass improves the stop order inside every route.

Stores whose demand is larger than one vehicle load are split into several
full-load trips automatically.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088


def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Great-circle distance matrix in km (road distance is usually ~1.2-1.4x)."""
    lat_r, lon_r = np.radians(lat), np.radians(lon)
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat_r)[:, None] * np.cos(lat_r)[None, :] * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _route_length(route: list[int], dist: np.ndarray) -> float:
    path = [0] + route + [0]
    return float(sum(dist[a, b] for a, b in zip(path[:-1], path[1:])))


def _two_opt(route: list[int], dist: np.ndarray) -> list[int]:
    best = route[:]
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                if _route_length(cand, dist) + 1e-9 < _route_length(best, dist):
                    best, improved = cand, True
    return best


def _clarke_wright(dist: np.ndarray, demand: np.ndarray, capacity: float) -> list[list[int]]:
    n = len(demand)  # node 0 is the depot, stops are 1..n-1
    routes = {i: [i] for i in range(1, n)}
    load = {i: demand[i] for i in range(1, n)}
    where = {i: i for i in range(1, n)}  # stop -> route id
    savings = sorted(
        ((dist[0, i] + dist[0, j] - dist[i, j], i, j)
         for i in range(1, n) for j in range(i + 1, n)),
        reverse=True,
    )
    for s, i, j in savings:
        if s <= 1e-9:
            break
        ri, rj = where[i], where[j]
        if ri == rj:
            continue
        a, b = routes[ri], routes[rj]
        if load[ri] + load[rj] > capacity + 1e-9:
            continue
        # i and j must be route endpoints so that they can be joined
        if a[-1] == i and b[0] == j:
            merged = a + b
        elif a[0] == i and b[-1] == j:
            merged = b + a
        elif a[0] == i and b[0] == j:
            merged = a[::-1] + b
        elif a[-1] == i and b[-1] == j:
            merged = a + b[::-1]
        else:
            continue
        routes[ri] = merged
        load[ri] = load[ri] + load[rj]
        for stop in routes[rj]:
            where[stop] = ri
        del routes[rj], load[rj]
    return list(routes.values())


@dataclass
class RoutePlan:
    routes: pd.DataFrame            # one row per route (vehicle trip)
    stops: pd.DataFrame             # one row per stop with route/sequence
    total_km: float
    direct_km: float                # every store served by its own round trip
    savings_pct: float
    vehicles_needed: int
    vehicles_available: int
    warnings: list = field(default_factory=list)


def plan_routes(depot: dict, stores: pd.DataFrame, *, vehicles: int = 3, capacity: float = 5000.0,
                speed_kmph: float = 35.0, service_min: float = 20.0,
                cost_per_km: float = 18.0) -> RoutePlan:
    """Plan delivery routes.

    depot  : {"name": str, "lat": float, "lon": float}
    stores : columns store, name, lat, lon, demand (units to deliver)
    """
    st = stores.copy()
    st["demand"] = pd.to_numeric(st["demand"], errors="coerce").fillna(0.0)
    st = st[st["demand"] > 0].reset_index(drop=True)
    warn: list[str] = []
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    if st.empty:
        empty = pd.DataFrame()
        return RoutePlan(empty, empty, 0.0, 0.0, 0.0, 0, vehicles, ["No store has demand to deliver."])

    # split oversize demands into full-load visits
    nodes = []
    for r in st.itertuples(index=False):
        remaining, part = float(r.demand), 1
        n_parts = int(np.ceil(remaining / capacity))
        if n_parts > 1:
            warn.append(f"Store {r.store} needs {remaining:,.0f} units (> vehicle capacity) - split into {n_parts} trips.")
        while remaining > 1e-9:
            q = min(capacity, remaining)
            label = r.name if n_parts == 1 else f"{r.name} (part {part}/{n_parts})"
            nodes.append({"store": int(r.store), "name": label, "lat": float(r.lat),
                          "lon": float(r.lon), "demand": q})
            remaining -= q
            part += 1
    nd = pd.DataFrame(nodes)

    lat = np.r_[float(depot["lat"]), nd["lat"].to_numpy()]
    lon = np.r_[float(depot["lon"]), nd["lon"].to_numpy()]
    dist = haversine_matrix(lat, lon)
    dem = np.r_[0.0, nd["demand"].to_numpy()]

    routes = _clarke_wright(dist, dem, capacity)
    routes = [_two_opt(r, dist) for r in routes]
    routes.sort(key=lambda r: -_route_length(r, dist))

    route_rows, stop_rows = [], []
    for k, r in enumerate(routes, start=1):
        km = _route_length(r, dist)
        load = float(dem[r].sum())
        hours = km / speed_kmph + len(r) * service_min / 60.0
        assigned = k <= vehicles
        route_rows.append({
            "route": k, "vehicle": f"Vehicle {k}" if assigned else f"EXTRA vehicle {k - vehicles}",
            "stops": len(r), "load_units": load, "capacity_used_pct": 100.0 * load / capacity,
            "distance_km": km, "drive_hours": hours, "cost": km * cost_per_km,
            "assigned": assigned,
        })
        path = [0] + r
        cum = 0.0
        for seq, node in enumerate(r, start=1):
            cum += dist[path[seq - 1], node]
            stop_rows.append({
                "route": k, "sequence": seq, "store": int(nd.loc[node - 1, "store"]),
                "name": nd.loc[node - 1, "name"], "lat": nd.loc[node - 1, "lat"],
                "lon": nd.loc[node - 1, "lon"], "deliver_units": float(dem[node]),
                "km_from_depot_along_route": cum,
            })

    direct = float(sum(2 * dist[0, i] for i in range(1, len(dem))))
    total = float(sum(r["distance_km"] for r in route_rows))
    if len(routes) > vehicles:
        warn.append(f"{len(routes)} routes are needed but only {vehicles} vehicle(s) are available - "
                    f"{len(routes) - vehicles} extra vehicle trip(s) marked EXTRA.")
    return RoutePlan(pd.DataFrame(route_rows), pd.DataFrame(stop_rows), total, direct,
                     100.0 * (direct - total) / direct if direct > 0 else 0.0,
                     len(routes), vehicles, warn)
