"""Vectorised recursive demand forecasting with the Stage 5 XGBoost pipeline.

Stage 7 forecasts one store-item pair at a time. This module does exactly the
same maths (same features, same recursion) but predicts all pairs together for
every future day, which is much faster (500 pairs x 30 days in a few seconds).

Recursive forecasting in one sentence: to predict day t+1 the model needs
``lag_1`` (sales of day t); if day t is itself a forecast, the forecast is used
as if it were the actual sales value.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

FEATURES = config.FEATURES
WINDOW = config.HISTORY_WINDOW


@dataclass
class ForecastResult:
    pairs: pd.DataFrame            # columns: store, item (one row per pair)
    dates: pd.DatetimeIndex        # forecast dates (length h)
    values: np.ndarray             # (n_pairs, h) forecast units
    lower: np.ndarray              # (n_pairs, h) lower end of ~90 % band
    upper: np.ndarray              # (n_pairs, h) upper end of ~90 % band
    sigma: np.ndarray              # (n_pairs,) error std used for the band
    recent_std: np.ndarray         # (n_pairs,) std of last 30 actual days
    recent_mean: np.ndarray        # (n_pairs,) mean of last 30 actual days
    last_history_date: pd.Timestamp
    skipped: list = field(default_factory=list)
    band_source: str = "recent 30-day variability"

    # ---- helpers ---------------------------------------------------------
    @property
    def horizon(self) -> int:
        return int(self.values.shape[1])

    @property
    def n_pairs(self) -> int:
        return int(self.values.shape[0])

    def index_of(self, store: int, item: int) -> int:
        match = self.pairs.index[(self.pairs.store == store) & (self.pairs.item == item)]
        if len(match) == 0:
            raise KeyError(f"No forecast for store={store}, item={item}")
        return int(match[0])

    def series(self, store: int, item: int) -> pd.DataFrame:
        i = self.index_of(store, item)
        return pd.DataFrame({
            "date": self.dates, "forecast_sales": self.values[i],
            "lower": self.lower[i], "upper": self.upper[i],
        })

    def long(self) -> pd.DataFrame:
        n, h = self.values.shape
        return pd.DataFrame({
            "date": np.tile(self.dates.to_numpy(), n),
            "store": np.repeat(self.pairs["store"].to_numpy(), h),
            "item": np.repeat(self.pairs["item"].to_numpy(), h),
            "forecast_sales": self.values.ravel(),
        })

    def daily_total(self) -> pd.DataFrame:
        return pd.DataFrame({"date": self.dates, "forecast_sales": self.values.sum(axis=0)})

    def subset(self, mask: np.ndarray) -> "ForecastResult":
        mask = np.asarray(mask, dtype=bool)
        return ForecastResult(
            pairs=self.pairs[mask].reset_index(drop=True), dates=self.dates,
            values=self.values[mask], lower=self.lower[mask], upper=self.upper[mask],
            sigma=self.sigma[mask], recent_std=self.recent_std[mask],
            recent_mean=self.recent_mean[mask], last_history_date=self.last_history_date,
            skipped=self.skipped, band_source=self.band_source,
        )


def _history_matrix(history: pd.DataFrame):
    """Return (pairs, last-30-day matrix, last date, skipped list)."""
    hist = history.sort_values(["store", "item", "date"])
    grp = hist.groupby(["store", "item"], sort=True)
    last_per_pair = grp["date"].max()
    global_last = last_per_pair.max()

    tail = grp.tail(WINDOW).copy()
    tail["_k"] = tail.groupby(["store", "item"], sort=True).cumcount()
    wide = tail.pivot(index=["store", "item"], columns="_k", values="sales")

    skipped = []
    keep = np.ones(len(wide), dtype=bool)
    for pos, (key, row) in enumerate(wide.iterrows()):
        if row.isna().any() or wide.shape[1] < WINDOW:
            skipped.append((int(key[0]), int(key[1]), "fewer than 30 days of history"))
            keep[pos] = False
        elif last_per_pair.loc[key] != global_last:
            skipped.append((int(key[0]), int(key[1]), "history ends before the latest date"))
            keep[pos] = False
    wide = wide[keep]
    pairs = wide.index.to_frame(index=False).astype(int).reset_index(drop=True)
    return pairs, wide.to_numpy(dtype=float), pd.Timestamp(global_last), skipped


def forecast_all(model, history: pd.DataFrame, horizon: int = 30,
                 residual_std: pd.Series | None = None) -> ForecastResult:
    """Forecast ``horizon`` days for every store-item pair in ``history``."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1 day")
    pairs, H, last_date, skipped = _history_matrix(history)
    if len(pairs) == 0:
        raise RuntimeError("No store-item pair has 30 days of history; cannot forecast.")

    stores = pairs["store"].to_numpy()
    items = pairs["item"].to_numpy()
    recent_std = H.std(axis=1, ddof=1)
    recent_mean = H.mean(axis=1)

    out = np.zeros((len(pairs), horizon))
    dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    window = H.copy()
    for step, day in enumerate(dates):
        iso_week = int(day.isocalendar().week)
        X = pd.DataFrame({
            "store": stores, "item": items,
            "year": day.year, "month": day.month, "day": day.day,
            "day_of_week": day.day_of_week, "day_of_year": day.day_of_year,
            "week_of_year": iso_week, "is_weekend": int(day.day_of_week >= 5),
            "lag_1": window[:, -1], "lag_7": window[:, -7], "lag_30": window[:, -30],
            "rolling_mean_7": window[:, -7:].mean(axis=1),
            "rolling_mean_14": window[:, -14:].mean(axis=1),
            "rolling_mean_30": window[:, -30:].mean(axis=1),
        })[FEATURES]
        pred = np.clip(np.asarray(model.predict(X), dtype=float), 0.0, None)
        out[:, step] = pred
        window = np.concatenate([window[:, 1:], pred[:, None]], axis=1)

    if residual_std is not None:
        keys = list(zip(stores, items))
        sigma = np.array([residual_std.get(k, np.nan) for k in keys], dtype=float)
        sigma = np.where(np.isnan(sigma), recent_std, sigma)
        band_source = "2017 test-set errors (one-step-ahead)"
    else:
        sigma = recent_std
        band_source = "recent 30-day variability"

    lower = np.clip(out - config.BAND_Z * sigma[:, None], 0.0, None)
    upper = out + config.BAND_Z * sigma[:, None]
    return ForecastResult(pairs=pairs, dates=dates, values=out, lower=lower, upper=upper,
                          sigma=sigma, recent_std=recent_std, recent_mean=recent_mean,
                          last_history_date=last_date, skipped=skipped,
                          band_source=band_source)


def feature_row_for_day(history_values, store: int, item: int, day) -> dict:
    """Features for one day - used by the worked-example page of the app."""
    ts = pd.Timestamp(day)
    vals = np.asarray(history_values, dtype=float)
    return {
        "store": int(store), "item": int(item), "year": ts.year, "month": ts.month,
        "day": ts.day, "day_of_week": int(ts.day_of_week), "day_of_year": int(ts.day_of_year),
        "week_of_year": int(ts.isocalendar().week), "is_weekend": int(ts.day_of_week >= 5),
        "lag_1": float(vals[-1]), "lag_7": float(vals[-7]), "lag_30": float(vals[-30]),
        "rolling_mean_7": float(vals[-7:].mean()), "rolling_mean_14": float(vals[-14:].mean()),
        "rolling_mean_30": float(vals[-30:].mean()),
    }
