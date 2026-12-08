"""Inventory maths: safety stock, reorder point, order quantity, stock projection.

Formulae (identical to Stage 7 when ``cover_days = 0`` and ``on_order = 0``):

    demand_during_lead_time (DDL) = sum of forecast demand over the lead time
    safety_stock (SS)            = z(service_level) * std_30d * sqrt(lead_time)
    reorder_point (ROP)          = DDL + SS
    order_up_to level            = ROP + cover_days * average daily forecast
    recommended_order_qty        = max(0, order_up_to - (current_stock + on_order))

``z`` is the standard-normal quantile of the service level (95 % -> 1.645).
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from .forecasting import ForecastResult

STATUS_ORDER = ["STOCKOUT_RISK", "REORDER", "STOCK_OK", "OVERSTOCK", "CONFIGURE_CURRENT_STOCK"]
STATUS_COLORS = {
    "STOCKOUT_RISK": "#d62728", "REORDER": "#ff7f0e", "STOCK_OK": "#2ca02c",
    "OVERSTOCK": "#1f77b4", "CONFIGURE_CURRENT_STOCK": "#7f7f7f",
}
STATUS_HELP = {
    "STOCKOUT_RISK": "Stock + inbound is below the demand expected during the lead time - will run out before a new order can arrive.",
    "REORDER": "Stock + inbound has reached the reorder point - place an order now.",
    "STOCK_OK": "Enough stock for now.",
    "OVERSTOCK": "More days of cover than the overstock threshold - capital is tied up.",
    "CONFIGURE_CURRENT_STOCK": "No current stock supplied for this item.",
}


def z_value(service_level: float) -> float:
    if not 0.5 < service_level < 1.0:
        raise ValueError(f"service_level must be between 0.5 and 1.0 (got {service_level})")
    return NormalDist().inv_cdf(service_level)


def recommend(fr: ForecastResult, params: pd.DataFrame, *, demand_multiplier: float = 1.0,
              cover_days: float = 0.0, overstock_days: float = 30.0,
              order_cost: float | None = None, unit_cost: float | None = None,
              holding_rate: float | None = None) -> pd.DataFrame:
    """Return one recommendation row per row of ``params`` that has a forecast.

    ``params`` columns: store, item, current_stock, lead_time_days,
    service_level and optionally on_order.
    """
    p = params.copy()
    if "on_order" not in p:
        p["on_order"] = 0.0
    p["on_order"] = pd.to_numeric(p["on_order"], errors="coerce").fillna(0.0)
    p["store"] = p["store"].astype(int)
    p["item"] = p["item"].astype(int)

    base = fr.pairs.copy()
    base["_i"] = np.arange(len(base))
    m = p.merge(base, on=["store", "item"], how="inner").reset_index(drop=True)
    if m.empty:
        return pd.DataFrame()

    idx = m["_i"].to_numpy()
    F = fr.values[idx] * float(demand_multiplier)
    h = F.shape[1]
    cum = F.cumsum(axis=1)

    lead_req = np.maximum(1, m["lead_time_days"].astype(float).round().astype(int).to_numpy())
    lead = np.minimum(lead_req, h)
    rows = np.arange(len(m))
    ddl = cum[rows, lead - 1]

    service = m["service_level"].astype(float).to_numpy()
    z = np.array([z_value(s) for s in service])
    std30 = fr.recent_std[idx] * 1.0
    safety = z * std30 * np.sqrt(lead)
    rop = ddl + safety
    avg_daily = F.mean(axis=1)
    order_up_to = rop + float(cover_days) * avg_daily

    stock = pd.to_numeric(m["current_stock"], errors="coerce").to_numpy(dtype=float)
    on_order = m["on_order"].to_numpy(dtype=float)
    position = stock + on_order
    order_qty = np.where(np.isnan(stock), np.nan, np.maximum(0.0, order_up_to - position))

    with np.errstate(divide="ignore", invalid="ignore"):
        cover = np.where(avg_daily > 0, stock / avg_daily, np.inf)
        pos_cover = np.where(avg_daily > 0, position / avg_daily, np.inf)

    status = np.full(len(m), "STOCK_OK", dtype=object)
    status[pos_cover > overstock_days] = "OVERSTOCK"
    status[position <= rop] = "REORDER"
    status[position < ddl] = "STOCKOUT_RISK"
    status[np.isnan(stock)] = "CONFIGURE_CURRENT_STOCK"

    # first day on which on-hand stock (without any new order) would hit zero
    remaining = stock[:, None] - cum
    runs_out = remaining <= 0
    first = np.where(runs_out.any(axis=1), runs_out.argmax(axis=1), -1)
    has = (first >= 0) & ~np.isnan(stock)
    stockout_date = pd.Series(fr.dates[np.where(has, first, 0)]).where(has)
    days_to_stockout = np.where(has, first + 1, np.nan)
    # an order must be placed `lead` days before the stock-out; never earlier than "today"
    # (today = last day of sales history)
    wait_days = np.where(has, np.maximum(first + 1 - lead_req, 0), 0)
    order_by = pd.Series(fr.last_history_date + pd.to_timedelta(wait_days, unit="D")).where(has)

    out = pd.DataFrame({
        "store": m["store"], "item": m["item"], "current_stock": stock, "on_order": on_order,
        "lead_time_days_used": lead, "service_level": service,
        "avg_daily_forecast": avg_daily,
        "forecast_demand_during_lead_time": ddl,
        "estimated_safety_stock": safety,
        "estimated_reorder_point": rop,
        "order_up_to_level": order_up_to,
        "recommended_order_qty": order_qty,
        "days_of_cover": cover,
        "expected_stockout_date": stockout_date,
        "days_to_stockout": days_to_stockout,
        "order_by_date": order_by,
        "status": status,
    })
    out["recommended_order_qty"] = out["recommended_order_qty"].round(0)

    if order_cost and unit_cost and holding_rate:
        annual = avg_daily * 365.0
        holding = float(unit_cost) * float(holding_rate)
        out["eoq_units"] = np.round(np.sqrt(2.0 * annual * float(order_cost) / holding), 0)
    return out


def simulate_policy(daily_demand: np.ndarray, dates, *, stock: float, on_order: float,
                    lead_time: int, reorder_point: float, order_up_to: float) -> pd.DataFrame:
    """Day-by-day projection of on-hand stock under a (reorder point, order-up-to) policy.

    Two projections are returned:
      * ``no_reorder``   - stock if nothing is ever ordered (inbound ``on_order`` still arrives)
      * ``with_policy``  - stock if the policy places an order whenever the inventory
                           position (on hand + on order) falls to the reorder point.
    Orders arrive ``lead_time`` days after they are placed. Unmet demand is lost.
    """
    demand = np.asarray(daily_demand, dtype=float)
    h = len(demand)
    lead_time = max(1, int(lead_time))

    def run(policy: bool):
        on_hand = float(stock)
        pipeline = [(lead_time, float(on_order))] if on_order > 0 else []
        onhand_end, receipts, orders, lost = [], [], [], []
        for d in range(1, h + 1):
            arrived = sum(q for (t, q) in pipeline if t == d)
            pipeline = [(t, q) for (t, q) in pipeline if t != d]
            on_hand += arrived
            sold = min(on_hand, demand[d - 1])
            lost.append(demand[d - 1] - sold)
            on_hand -= sold
            placed = 0.0
            position = on_hand + sum(q for _, q in pipeline)
            if policy and position <= reorder_point:
                placed = max(0.0, order_up_to - position)
                if placed > 0:
                    pipeline.append((d + lead_time, placed))
            onhand_end.append(on_hand)
            receipts.append(arrived)
            orders.append(placed)
        return np.array(onhand_end), np.array(receipts), np.array(orders), np.array(lost)

    base_stock, base_rec, _, base_lost = run(False)
    pol_stock, pol_rec, pol_orders, pol_lost = run(True)
    return pd.DataFrame({
        "date": pd.DatetimeIndex(dates), "forecast_demand": demand,
        "no_reorder": base_stock, "no_reorder_lost_units": base_lost,
        "with_policy": pol_stock, "receipts": pol_rec, "order_placed": pol_orders,
        "with_policy_lost_units": pol_lost,
    })


def demo_stock(fr: ForecastResult, seed: int = 42, lead_time_days: int = 7,
               service_level: float = 0.95) -> pd.DataFrame:
    """Reproducible *demonstration* stock levels (the dataset has no real stock)."""
    rng = np.random.default_rng(seed)
    days_cover = rng.uniform(2.0, 45.0, size=fr.n_pairs)
    stock = np.round(fr.recent_mean * days_cover)
    return pd.DataFrame({
        "store": fr.pairs["store"], "item": fr.pairs["item"],
        "current_stock": stock, "on_order": 0.0,
        "lead_time_days": lead_time_days, "service_level": service_level,
    })
