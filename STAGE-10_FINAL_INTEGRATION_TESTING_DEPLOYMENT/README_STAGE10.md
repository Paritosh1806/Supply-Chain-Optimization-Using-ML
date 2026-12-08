# STAGE 10 – FINAL INTEGRATION, TESTING AND DEPLOYMENT

## 1. Introduction

Stage 10 focuses on integrating all project components, verifying the generated outputs, testing the dashboard, and preparing the project for local execution.

Project title: AI-Based Supply Chain Optimization Using Machine Learning

## 2. Project Structure

The project is organized into the following stages:

1. Stage 1 – Environment Setup
2. Stage 2 – Dataset Understanding
3. Stage 3 – Data Preprocessing
4. Stage 4 – Exploratory Data Analysis
5. Stage 5 – Model Training
6. Stage 6 – Model Evaluation
7. Stage 7 – Demand Forecasting
8. Stage 8 – Streamlit Application
9. Stage 9 – Dashboard Development
10. Stage 10 – Final Integration, Testing and Deployment

Stage 1 involved setting up Python, the virtual environment, libraries and development environment. It does not have a separate stage folder.

## 3. Dataset Integration

Dataset: Kaggle Store Item Demand Forecasting Challenge

Original dataset:
- Rows: 913,000
- Columns: 4
- Date range: 2013-01-01 to 2017-12-31
- Stores: 10
- Items: 50
- Store-item combinations: 500

The preprocessing stage generated a processed dataset containing:
- Rows: 898,000
- Columns: 17
- Date features
- Lag features
- Rolling average features

The processed dataset was used for exploratory analysis and model development.

## 4. Model Evaluation

Random Forest, XGBoost and a Seasonal Naive baseline were evaluated.

### Validation results (2016)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 6.234 | 8.144 | 0.9284 |
| XGBoost | 6.071 | 7.927 | 0.9322 |
| Seasonal Naive (lag 7) | 8.647 | 11.326 | 0.8615 |

### Final test results (2017)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 6.416 | 8.407 | 0.9290 |
| XGBoost | 6.248 | 8.199 | 0.9325 |
| Seasonal Naive (lag 7) | 8.841 | 11.597 | 0.8649 |

XGBoost achieved the best results on the validation and test datasets.

The 2016 validation period was used for model selection. The 2017 test period was retained as the final generalization estimate.

### Important features

The leading XGBoost features were:
- 7-day rolling mean
- 14-day rolling mean
- 7-day lag
- Weekend indicator
- Day of week

Recent historical sales patterns were important predictors of future demand.

## 5. Demand Forecasting

The demand forecasting module uses the selected XGBoost model.

Forecast configuration:
- Forecast horizon: 30 days
- Stores: 10
- Items: 50
- Store-item combinations: 500
- Total forecast records: 15,000
- Forecast period: 2018-01-01 to 2018-01-30

Generated files are stored in `stage6_7_outputs/`:

- `daily_demand_summary_30d.csv`
- `demand_forecast_30d.csv`
- `inventory_parameters_template.csv`
- `inventory_recommendations.csv`
- `evaluation_summary.json`
- `model_evaluation.csv`
- `feature_importance.csv`
- `test_predictions_2017.csv`

The inventory parameter template allows users to provide current stock, lead time and service level.

The default lead time of 7 days and service level of 95% are configurable assumptions. Actual stock information must be entered before meaningful order quantities can be calculated.

The forecast is based on historical data ending in 2017. It is not a live forecast for the current date.

## 6. Streamlit Dashboard Integration

The Streamlit application is located in:

`STAGE-8_STREAMLIT_APP/`

The dashboard includes eight pages:

1. Overview
2. Demand Forecast
3. Expected Stock
4. Inventory Optimizer
5. Route Optimization
6. Model Performance
7. ERP Integration
8. How It Works

### Running the dashboard

From the project root, activate the virtual environment if it is not already active:

```powershell
.\venv\Scripts\Activate.ps1
```

Navigate to the application folder:

```powershell
cd .\STAGE-8_STREAMLIT_APP
```

Start the application:

```powershell
streamlit run app.py
```

Open the local address:

`http://localhost:8501`

### Dashboard verification

The following interactive features were manually checked:

- Demand forecast store and item selection
- Forecast chart and CSV download
- Expected stock adjustments and stock projections
- Inventory optimizer filters and recommendations
- CSV, JSON and purchase order downloads
- Route optimization vehicle capacity settings
- Model performance metrics and comparison charts

The ERP Integration page documents possible integration approaches. A live ERP connection has not been established as part of this project.

## 7. Automated Testing

The Streamlit application tests were executed using:

```powershell
python -m pytest .\STAGE-8_STREAMLIT_APP\tests -q
```

Latest recorded result:

- Tests passed: 30
- Tests failed: 0
- Warnings: 1

The warning concerns a Starlette deprecation notice involving httpx and the test client. The test suite passed successfully.

## 8. Dashboard Documentation and Screenshots

Stage 9 documentation is stored in:

`STAGE-9_DASHBOARD_DEVELOPMENT/`

It contains:
- `README_STAGE9.md`
- 29 dashboard screenshots
- Screenshots organized into eight dashboard page folders

## 9. Inventory and Route Optimization Notes

The inventory optimizer uses forecast demand, safety stock, lead time and service-level assumptions.

Actual current stock must be provided for meaningful reorder recommendations.

The route optimization module uses sample coordinates and straight-line distances. These are not actual road distances or live navigation routes.

## 10. Limitations

- The forecasting dataset ends on 2017-12-31.
- Forecast dates begin on 2018-01-01.
- Inventory recommendations require actual stock information.
- Lead time and service level are configurable assumptions.
- Dashboard sample inventory is demonstration data, not live warehouse inventory.
- Route optimization uses sample coordinates and straight-line distances.
- The ERP page describes integration options but does not establish a live ERP connection.
- The application is prepared for local execution; cloud deployment has not been verified.

## 11. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- Plotly
- FastAPI
- Pytest

## 12. Stage 10 Conclusion

The project components from dataset preparation through demand forecasting and dashboard development have been integrated and reviewed.

Model evaluation outputs, forecast files, inventory templates, feature importance and test predictions have been inspected.

The Streamlit dashboard has undergone manual verification, and its automated test suite passed 30 tests.

This stage documents the integration and verification work completed. Final repository checks and version-control operations are handled separately.
