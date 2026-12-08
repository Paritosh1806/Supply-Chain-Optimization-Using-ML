"""The bundled 400-day history cache must give the same forecasts as the full dataset."""
import numpy as np

from scm_engine import config, data, forecasting


def test_cache_gives_same_forecast(model, history):
    cache = data.load_history(config.APP_DIR / "data_cache" / "history_last_400d.csv")
    a = forecasting.forecast_all(model, history, 14)
    b = forecasting.forecast_all(model, cache, 14)
    assert (a.pairs.values == b.pairs.values).all()
    assert np.abs(a.values - b.values).max() < 1e-6
