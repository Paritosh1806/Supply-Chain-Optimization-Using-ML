"""Small UI helpers shared by all pages."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from scm_engine.inventory import STATUS_COLORS


def _ver(v: str):
    parts = []
    for p in v.split(".")[:3]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts)


NEW_WIDTH_API = _ver(st.__version__) >= (1, 49, 0)


def stretch() -> dict:
    """Full-width kwargs that work on old and new Streamlit versions."""
    return {"width": "stretch"} if NEW_WIDTH_API else {"use_container_width": True}


def style_fig(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, title=title,
                      margin=dict(l=10, r=10, t=85 if title else 40, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                      hovermode="x unified")
    return fig


def show(fig: go.Figure, **kw):
    st.plotly_chart(fig, **stretch(), **kw)


def table(df, **kw):
    """Show a table; small tables are shown in full (up to 16 rows) instead of scrolling."""
    if "height" not in kw:
        n = len(getattr(df, "data", df))
        kw["height"] = 38 + 35 * min(max(n, 1), 16)
    st.dataframe(df, hide_index=True, **stretch(), **kw)


def present(df, today=None):
    """Display copy: dates as text, and an order-by date that is already due shown as NOW."""
    import pandas as pd
    out = df.copy()
    if today is not None and "order_by_date" in out:
        due = out["order_by_date"].notna() & (out["order_by_date"] <= pd.Timestamp(today))
        out["order_by_date"] = out["order_by_date"].dt.strftime("%d %b %Y").where(~due, "NOW")
    for col in out.columns:
        if str(out[col].dtype).startswith("datetime"):
            out[col] = out[col].dt.strftime("%d %b %Y")
    return out.fillna({c: "-" for c in out.columns if out[c].dtype == object})


def button(label: str, **kw) -> bool:
    return st.button(label, **stretch(), **kw)


def download(label: str, data, file_name: str, mime: str, **kw):
    st.download_button(label, data=data, file_name=file_name, mime=mime, **stretch(), **kw)


def status_style(df):
    """Pandas Styler colouring the ``status`` column."""
    def color(v):
        c = STATUS_COLORS.get(v)
        return f"background-color: {c}; color: white; font-weight: 600" if c else ""
    styler = df.style
    if "status" in df:
        apply = getattr(styler, "map", None) or styler.applymap     # Styler.map needs pandas >= 2.1
        styler = apply(color, subset=["status"])
    return styler


def info_box(text: str):
    st.info(text, icon="ℹ️")
