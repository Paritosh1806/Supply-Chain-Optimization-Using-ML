# STAGE 9 – DASHBOARD DEVELOPMENT

## 1. Introduction

Stage 9 focuses on developing and verifying an interactive web-based dashboard for the AI-Based Supply Chain Optimization Using Machine Learning project.

The dashboard provides a user-friendly interface to view demand forecasts, monitor inventory, optimize stock levels, plan delivery routes and understand model performance.

The Streamlit application developed as part of the integrated project package is located in `STAGE-8_STREAMLIT_APP`.

## 2. Objectives

- Develop an interactive dashboard for supply chain management.
- Display machine learning-based demand forecasts.
- Monitor inventory levels and stockout risks.
- Generate inventory and reorder recommendations.
- Optimize delivery routes.
- Provide model performance information.
- Support ERP integration through file exchange and REST API options.

## 3. Technologies Used

- Python 3.11
- Streamlit
- Pandas
- NumPy
- XGBoost
- Scikit-learn
- Matplotlib
- FastAPI
- Plotly

## 4. Dashboard Modules

The dashboard contains the following eight modules:

1. **Overview:** Displays important supply chain indicators, forecast demand and inventory summaries.
2. **Demand Forecast:** Displays historical sales and 30-day demand forecasts.
3. **Expected Stock:** Shows projected stock levels, days of cover and reorder information.
4. **Inventory Optimizer:** Generates inventory recommendations and purchase-order information.
5. **Route Optimization:** Plans delivery routes based on delivery quantities and vehicle constraints.
6. **Model Performance:** Compares Random Forest, XGBoost and Seasonal Naive forecasting results.
7. **ERP Integration:** Explains file exchange, REST API, Python library and standalone integration methods.
8. **How It Works:** Explains the complete process from historical sales data to demand forecasting, inventory decisions and delivery planning.

## 5. Interactive Features

The following dashboard features were checked:

- Store and item selection in Demand Forecast.
- Dynamic forecast chart updates.
- Forecast CSV download.
- Inventory status and store filters.
- Inventory CSV and JSON downloads.
- Purchase-order lines download.
- Vehicle capacity adjustment in Route Optimization.
- Current stock adjustment in Expected Stock.
- Updates to stock status, days of cover and recommended order quantity.

All the above features were observed to work during manual testing.

## 6. Model Performance

The dashboard displays the following Stage 6 test results:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 6.416 | 8.407 | 0.929 |
| XGBoost | 6.248 | 8.199 | 0.932 |
| Seasonal Naive | 8.841 | 11.597 | 0.865 |

XGBoost achieved the best test performance among the three evaluated approaches.

## 7. Automated Testing

Automated tests were executed using Pytest.

Command:

`python -m pytest tests -q`

Test results:

- Total tests passed: 30
- Failed tests: 0
- Warnings: 1
- Execution time: 23.32 seconds

All 30 automated tests passed successfully.

A deprecation warning related to the Starlette test client and HTTPX compatibility was displayed. It did not cause any test failures.

## 8. Limitations and Assumptions

- The original sales dataset does not contain actual inventory stock levels. Demonstration stock values are used in the dashboard.
- The 7-day supplier lead time and 95% service level are configurable assumptions.
- The forecast dates begin in January 2018 because the historical dataset ends on 31 December 2017.
- Route planning uses sample store coordinates and estimated straight-line distances rather than actual road distances.
- Live ERP connectivity has not been established merely by displaying the integration options.

## 9. Conclusion

Stage 9 provides an interactive dashboard for visualizing demand forecasts, monitoring inventory, generating reorder recommendations, planning delivery routes and understanding model performance.

The dashboard's interactive features were manually checked, and all 30 automated tests passed successfully.

The dashboard provides a user-friendly interface for demonstrating the capabilities of the AI-Based Supply Chain Optimization Using Machine Learning system.