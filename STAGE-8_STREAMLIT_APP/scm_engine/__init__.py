"""Supply-chain decision engine used by the Streamlit app and the REST API."""
from . import config, data, erp, forecasting, inventory, routing  # noqa: F401

__version__ = "1.0.0"
