"""Adapters that make the engine pluggable into any ERP / WMS.

An ERP never has to know about this project's internals. It only has to:
  * export a stock table (CSV, Excel or JSON) with any column names, and
  * read back recommendations as CSV or JSON  (or call the REST API in api.py).

``suggest_mapping`` guesses which column of the ERP export is which field and
``apply_mapping`` renames them, so a file with headers such as ``SKU``,
``Location`` and ``OnHand`` works without code changes.
"""
from __future__ import annotations

import io
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

REQUIRED_FIELDS = ["store", "item", "current_stock"]
OPTIONAL_FIELDS = {"on_order": 0.0, "lead_time_days": 7, "service_level": 0.95}
ALL_FIELDS = REQUIRED_FIELDS + list(OPTIONAL_FIELDS)

ALIASES = {
    "store": ["store", "store_id", "storeid", "location", "location_id", "site", "warehouse", "branch", "outlet"],
    "item": ["item", "item_id", "itemid", "sku", "product", "product_id", "material", "article", "part_no"],
    "current_stock": ["current_stock", "on_hand", "onhand", "qty_on_hand", "quantity_on_hand", "stock",
                      "inventory", "stock_qty", "available_qty", "in_stock"],
    "on_order": ["on_order", "onorder", "inbound", "in_transit", "open_po_qty", "incoming", "pending_receipt"],
    "lead_time_days": ["lead_time_days", "lead_time", "leadtime", "supplier_lead_time", "lt_days", "lead"],
    "service_level": ["service_level", "servicelevel", "target_service", "csl", "service"],
}


def _norm(name: str) -> str:
    return "".join(ch for ch in str(name).lower().replace(" ", "_") if ch.isalnum() or ch == "_")


def suggest_mapping(columns) -> dict:
    """Map each engine field to the best-matching column name (or None)."""
    normalized = {_norm(c): c for c in columns}
    mapping = {}
    for fld, names in ALIASES.items():
        mapping[fld] = next((normalized[n] for n in names if n in normalized), None)
    return mapping


def apply_mapping(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    cols = {src: fld for fld, src in mapping.items() if src}
    return df.rename(columns=cols)[[c for c in ALL_FIELDS if c in cols.values()]].copy()


def read_table(source, filename: str | None = None) -> pd.DataFrame:
    """Read CSV / Excel / JSON from a path or an uploaded file object."""
    name = (filename or getattr(source, "name", str(source))).lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(source)
    if name.endswith(".json"):
        raw = source.read() if hasattr(source, "read") else open(source, "rb").read()
        data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        if isinstance(data, dict):
            data = data.get("items") or data.get("data") or data.get("inventory") or []
        return pd.DataFrame(data)
    return pd.read_csv(source)


def validate_inventory(df: pd.DataFrame, known_pairs: pd.DataFrame | None = None,
                       default_lead: float = 7, default_service: float = 0.95):
    """Clean an inventory table. Returns (clean_df, issues) - never raises on bad rows."""
    issues: list[str] = []
    missing = [c for c in REQUIRED_FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}. Required: {REQUIRED_FIELDS}")
    out = df.copy()

    for c in ("store", "item"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    bad = out[["store", "item"]].isna().any(axis=1)
    if bad.any():
        issues.append(f"Dropped {int(bad.sum())} row(s) with a non-numeric store/item id.")
        out = out[~bad]
    out["store"] = out["store"].astype(int)
    out["item"] = out["item"].astype(int)

    out["current_stock"] = pd.to_numeric(out["current_stock"], errors="coerce")
    neg = out["current_stock"] < 0
    if neg.any():
        issues.append(f"{int(neg.sum())} negative stock value(s) were set to 0.")
        out.loc[neg, "current_stock"] = 0.0
    if out["current_stock"].isna().any():
        issues.append(f"{int(out['current_stock'].isna().sum())} row(s) have no stock value (status: CONFIGURE_CURRENT_STOCK).")

    for fld, default in [("on_order", 0.0), ("lead_time_days", default_lead), ("service_level", default_service)]:
        if fld not in out:
            out[fld] = default
        out[fld] = pd.to_numeric(out[fld], errors="coerce")
    out["on_order"] = out["on_order"].fillna(0.0).clip(lower=0.0)

    lt_bad = out["lead_time_days"].isna() | (out["lead_time_days"] < 1)
    if lt_bad.any():
        issues.append(f"{int(lt_bad.sum())} invalid lead time(s) replaced by {default_lead} days.")
        out.loc[lt_bad, "lead_time_days"] = default_lead

    pct = out["service_level"] > 1.0
    if pct.any():                       # 95 -> 0.95
        out.loc[pct, "service_level"] = out.loc[pct, "service_level"] / 100.0
    sl_bad = out["service_level"].isna() | (out["service_level"] <= 0.5) | (out["service_level"] >= 1.0)
    if sl_bad.any():
        issues.append(f"{int(sl_bad.sum())} invalid service level(s) (must be 50-100 %) replaced by {default_service:.0%}.")
        out.loc[sl_bad, "service_level"] = default_service

    dup = out.duplicated(["store", "item"], keep="last")
    if dup.any():
        issues.append(f"{int(dup.sum())} duplicate store-item row(s) - the last one was kept.")
        out = out[~dup]

    if known_pairs is not None:
        known = set(zip(known_pairs["store"], known_pairs["item"]))
        unknown = ~pd.Series([k in known for k in zip(out["store"], out["item"])], index=out.index)
        if unknown.any():
            issues.append(f"Dropped {int(unknown.sum())} row(s) for store-item pairs the model has no history for.")
            out = out[~unknown]

    out = out[["store", "item", "current_stock", "on_order", "lead_time_days", "service_level"]]
    return out.sort_values(["store", "item"]).reset_index(drop=True), issues


# ---------------------------------------------------------------- export
def _clean(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if pd.isna(value) else round(float(value), 4)
    if isinstance(value, (pd.Timestamp, datetime)):
        return None if pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")
    if value is pd.NaT:
        return None
    return value


def recommendations_payload(recs: pd.DataFrame, meta: dict | None = None) -> dict:
    """Plain-JSON document an ERP can ingest."""
    items = [{k: _clean(v) for k, v in row.items()} for row in recs.to_dict(orient="records")]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "AI-Based Supply Chain Optimization (XGBoost)",
        "meta": meta or {},
        "count": len(items),
        "items": items,
    }


def to_json_bytes(payload: dict) -> bytes:
    return json.dumps(payload, indent=2).encode("utf-8")


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
