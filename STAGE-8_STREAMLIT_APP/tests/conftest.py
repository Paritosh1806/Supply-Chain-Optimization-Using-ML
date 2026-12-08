import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from scm_engine import data, forecasting  # noqa: E402


@pytest.fixture(scope="session")
def model():
    return data.load_model()


@pytest.fixture(scope="session")
def history():
    return data.load_history()


@pytest.fixture(scope="session")
def fr30(model, history):
    return forecasting.forecast_all(model, history, 30, data.load_residual_std())
