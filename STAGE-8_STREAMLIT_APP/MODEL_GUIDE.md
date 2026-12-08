# How the System Works - Guide with a Worked Example

All numbers below are for **Store 1, Item 1**, forecasting from **31 Dec 2017** (the last day in the data),
with 60 units in stock, 7-day lead time and 95 % service level. The *How It Works* page of the app reproduces
them live for any store-item.

## 1. The problem
A shop must decide **how much to order and when**. Too little stock loses sales; too much ties up money.
Both decisions start from one question: *how many units will we sell in the coming days?*

## 2. Data
Kaggle *Store Item Demand Forecasting*: daily sales of 50 items in 10 stores, 2013-2017 (913,000 rows,
500 store-item series). Stage 3 adds calendar features, lag features and rolling means (898,000 usable rows).

## 3. Features (what the model sees)
For the forecast day Monday 1 Jan 2018 the model receives:

| Feature | Value | Meaning |
|---|---:|---|
| store, item | 1, 1 | which series |
| year, month, day | 2018, 1, 1 | calendar |
| day_of_week | 0 | Monday |
| day_of_year, week_of_year | 1, 1 | seasonality |
| is_weekend | 0 | |
| lag_1 | 23 | sales yesterday |
| lag_7 | 13 | sales one week earlier |
| lag_30 | 16 | sales 30 days earlier |
| rolling_mean_7 / 14 / 30 | 18.14 / 16.00 / 17.13 | recent averages |

(Last 10 days of sales: 6, 18, 19, 13, 16, 14, 19, 15, 27, 23.)

## 4. The model
`Pipeline = OneHotEncoder(store, item) + XGBRegressor`.
XGBoost builds 500 shallow decision trees one after another; each tree fixes the errors left by the previous
ones (learning rate 0.03, depth 8). The prediction for 1 Jan 2018 is **12.83 units**.

Training used data before 2016; 2016 was used for choosing between models; 2017 was kept for one final test.
Results on 2017: **MAE 6.25, RMSE 8.20, R² 0.932** (Random Forest: MAE 6.42; "same as last week" baseline: MAE 8.84).

## 5. Recursive 30-day forecast
Tomorrow's `lag_1` is yesterday's sales - but for day 2 yesterday is itself a forecast.
So the day-1 forecast (12.83) is fed back in as `lag_1` for day 2, and so on for 30 days.
Forecasts for the first three days: 12.83, 14.71, 15.00. Errors can accumulate with distance, which is why
the app warns that horizons above 30 days are less reliable.

## 6. Inventory decision
| Step | Formula | Value |
|---|---|---:|
| Demand during lead time | sum of the next 7 forecasts | 110.9 |
| z for 95 % service | normal quantile | 1.645 |
| Variability | std. dev. of last 30 days | 5.59 |
| Safety stock | z × σ × √L = 1.645 × 5.59 × √7 | 24.3 |
| Reorder point | 110.9 + 24.3 | 135.2 |
| Order quantity (Stage 7 rule, cover 0) | max(0, 135.2 − 60) | 75 |
| Order quantity (app default, cover 7 days) | max(0, 135.2 + 7 × 15.8 − 60) | 186 |

With 60 units (3.8 days of cover) the item is flagged **STOCKOUT_RISK**: stock would run out about 5 Jan,
but a new order needs 7 days to arrive, so the order is due **now**.

Status rules: `STOCKOUT_RISK` (stock + inbound < demand during lead time), `REORDER` (≤ reorder point),
`OVERSTOCK` (more than the threshold days of cover), `STOCK_OK`, `CONFIGURE_CURRENT_STOCK` (no stock supplied).

## 7. Expected stock
The *Expected Stock* page simulates each of the next days: stock = previous stock − forecast demand,
plus deliveries. A new order is placed whenever on-hand + on-order falls to the reorder point and arrives
after the lead time. It also shows what happens if nothing is ordered.

## 8. Delivery routes
Stores that need stock become stops. **Clarke-Wright savings**: start with one trip per store; merge two trips
if `d(depot,A) + d(depot,B) − d(A,B)` is large and the truck is not full; then **2-opt** removes crossings.
A store needing more than one truck load is split into several trips.

## 9. Standalone vs ERP
The decision engine (`scm_engine/`) has no screen code. The dashboard, the REST API (`api.py`) and the
CSV/JSON import-export all call the same functions, so results are identical in every setup.

## 10. Limitations (be ready to state them)
* No real stock, cost, lead-time or location data in the dataset - those inputs are assumptions or demo values.
* Forecast uncertainty band uses one-day-ahead errors; multi-day errors are larger.
* Only the 500 trained store-item series can be forecast; new products need new training data.
* Routing is a heuristic (not guaranteed optimal) with straight-line distances.
