"""Headless smoke test: every page of the Streamlit app renders without an exception."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["📊 Overview", "📈 Demand Forecast", "📦 Expected Stock", "🧮 Inventory Optimizer",
         "🚚 Route Optimization", "🎯 Model Performance", "🔌 ERP Integration", "🎓 How It Works"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.title) >= 1


def test_horizon_and_demand_changes():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.sidebar.select_slider(key="horizon").set_value(14).run()
    at.sidebar.slider(key="demand_mult").set_value(1.5).run()
    assert not at.exception, [e.value for e in at.exception]
