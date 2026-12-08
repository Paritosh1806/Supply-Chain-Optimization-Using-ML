# AI-Based Supply Chain Optimization Using Machine Learning

## 1. Project Overview

This project develops a Machine Learning-based demand forecasting and inventory decision-support system.

It analyzes historical store-level and item-level sales data to predict product demand. These predictions can support informed inventory planning, stock management and replenishment decisions.

The system implements and compares:
- Random Forest Regressor
- XGBoost Regressor
- Seasonal Naive baseline

It also generates 30-day demand forecasts, estimates inventory reorder points and provides an interactive Streamlit dashboard.

## 2. Problem Statement

Traditional supply chain management faces challenges such as inaccurate demand forecasting, excess inventory, stock shortages and inefficient inventory planning.

This project aims to address these challenges by analyzing historical sales patterns, forecasting future demand, evaluating prediction performance and supporting data-driven inventory decisions.

## 3. Project Objectives

- Analyze historical sales data.
- Perform data cleaning and preprocessing.
- Generate date-based, lag and rolling features.
- Perform Exploratory Data Analysis (EDA).
- Train Random Forest and XGBoost models.
- Evaluate and compare model performance.
- Generate future demand forecasts.
- Estimate safety stock and reorder points.
- Develop an interactive inventory decision-support dashboard.
- Test and document the integrated application.

## 4. Dataset Information

**Dataset:** Store Item Demand Forecasting Challenge
**Source:** Kaggle
**Original file:** `train.csv`

### Original dataset

- Rows: 913,000
- Columns: 4
- Date range: 2013-01-01 to 2017-12-31
- Stores: 10
- Items: 50
- Store-item combinations: 500
- Total recorded sales: 47,704,512 units

### Processed dataset

- Rows: 898,000
- Columns: 17
- Date range: 2013-01-31 to 2017-12-31

The processed dataset contains:
- Date, store, item and sales
- Calendar-based features
- Lag features (1, 7 and 30 days)
- Rolling mean features (7, 14 and 30 days)

The original and processed dataset CSV files are maintained locally and excluded from GitHub through `.gitignore`.

## 5. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning and evaluation |
| XGBoost | Gradient boosting model |
| Joblib | Model persistence |
| Streamlit | Interactive dashboard |
| Plotly | Interactive visualizations |
| FastAPI | Optional REST API |
| Pytest | Automated testing |
| Jupyter Notebook | Data exploration |
| VS Code | Development environment |
| Git and GitHub | Version control |

## 6. Project Implementation – All 10 Stages

### Stage 1 – Environment Setup

- Installed Python and required libraries.
- Created a Python virtual environment.
- Configured VS Code and PowerShell for development.

Stage 1 was an environment setup activity and does not have a separate stage folder.

### Stage 2 – Dataset Understanding

- Inspected the original dataset.
- Examined dataset dimensions, columns and data types.
- Checked missing values and duplicate records.
- Performed dataset quality checks.
- Prepared the dataset for preprocessing.

Folder: `STAGE-2_DATASET_UNDERSTANDING/`

### Stage 3 – Data Preprocessing and Feature Engineering

- Processed and sorted historical sales data.
- Generated date-based features.
- Created lag features for 1, 7 and 30 days.
- Created rolling mean features for 7, 14 and 30 days.
- Verified the processed dataset.

Final processed dataset: 898,000 rows and 17 columns.

Folder: `STAGE-3_DATA_PREPROCESSING/`

### Stage 4 – Exploratory Data Analysis

Performed:
- Daily sales analysis.
- Monthly and yearly sales analysis.
- Store-wise sales analysis.
- Item-wise sales analysis.
- Weekday and weekend sales comparison.
- Sales distribution analysis.
- Correlation analysis.

Key observations:
- Store 2 recorded the highest sales among stores.
- Store 7 recorded the lowest sales among stores.
- Items 15, 28 and 13 were among the highest-selling items.
- Average weekend sales were higher than average weekday sales in the analyzed data.

Generated visualizations are available in `eda_results/`.

Folder: `STAGE-4_EXPLORATORY_DATA_ANALYSIS/`

### Stage 5 – Machine Learning Model Training

Implemented and trained:
1. Random Forest Regressor
2. XGBoost Regressor

The models were developed using historical sales and engineered features.

Trained models are stored in `models/`.

Folder: `STAGE-5_MODEL_TRAINING/`

### Stage 6 – Model Evaluation

- Used chronological validation and test periods.
- Used 2016 data for validation and model selection.
- Used 2017 data for final held-out testing.
- Compared Random Forest and XGBoost.
- Evaluated against a Seasonal Naive baseline using lag-7 sales.
- Generated model evaluation and feature importance reports.
- Generated test-period predictions.

Folder: `STAGE-6_MODEL_EVALUATION/`

### Stage 7 – Demand Forecasting and Inventory Decision Support

- Loaded the trained XGBoost model.
- Generated recursive 30-day demand forecasts.
- Forecasted all 500 store-item combinations.
- Generated daily aggregated demand summaries.
- Created an editable inventory parameter template.
- Estimated safety stock and reorder points.
- Generated inventory recommendation outputs.

Forecast results:
- Forecast horizon: 30 days
- Store-item combinations: 500
- Forecast records: 15,000
- Forecast period: 2018-01-01 to 2018-01-30

Folder: `STAGE-7_DEMAND_FORECASTING/`

**Inventory assumptions:** The dataset does not contain actual stock quantities or supplier lead times. The initial template uses a configurable 7-day lead time and 95% service level. Actual stock quantities must be entered before meaningful order quantities can be calculated.

### Stage 8 – Streamlit Application

Developed an interactive dashboard with eight pages:

1. Overview
2. Demand Forecast
3. Expected Stock
4. Inventory Optimizer
5. Route Optimization
6. Model Performance
7. ERP Integration
8. How It Works

Dashboard capabilities include:
- Interactive demand forecasting.
- Store and item selection.
- Expected stock and stock projection.
- Inventory filtering and reorder recommendations.
- CSV, JSON and purchase order downloads.
- Route optimization using sample location data.
- Model performance comparison.
- Documentation of possible ERP integration approaches.

The application also includes a REST API implementation and a reusable Python engine.

Folder: `STAGE-8_STREAMLIT_APP/`

See:
- `STAGE-8_STREAMLIT_APP/README_STAGE8.md`
- `STAGE-8_STREAMLIT_APP/MODEL_GUIDE.md`

### Stage 9 – Dashboard Development and Documentation

- Organized dashboard screenshots.
- Documented the eight dashboard pages.
- Recorded dashboard functionality and manual verification.
- Organized screenshots into separate page folders.

Folder: `STAGE-9_DASHBOARD_DEVELOPMENT/`

Documentation: `README_STAGE9.md`

The folder contains 29 dashboard screenshots.

### Stage 10 – Final Integration, Testing and Deployment

- Reviewed the integrated project structure.
- Verified model evaluation outputs.
- Checked feature importance results.
- Verified test prediction records.
- Checked 30-day demand forecast outputs.
- Verified inventory parameter and recommendation templates.
- Reviewed dashboard functionality and automated tests.
- Prepared final integration documentation.

Folder: `STAGE-10_FINAL_INTEGRATION_TESTING_DEPLOYMENT/`

Documentation: `README_STAGE10.md`

## 7. Model Performance

The models were evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) and R-squared (R²).

Lower MAE and RMSE indicate smaller prediction errors. Higher R² indicates better explanatory performance.

### Validation Results – 2016

| Metric | Random Forest | XGBoost | Seasonal Naive |
|---|---:|---:|---:|
| MAE | 6.2345 | 6.0715 | 8.6466 |
| RMSE | 8.1443 | 7.9271 | 11.3260 |
| R² | 0.9284 | 0.9322 | 0.8615 |

### Final Test Results – 2017

| Metric | Random Forest | XGBoost | Seasonal Naive |
|---|---:|---:|---:|
| MAE | 6.4162 | 6.2485 | 8.8415 |
| RMSE | 8.4072 | 8.1990 | 11.5967 |
| R² | 0.9290 | 0.9325 | 0.8649 |

**Result:** XGBoost achieved the best performance on both validation and test datasets.

The 2016 validation results were used for model selection. The 2017 test results are reported separately as the final generalization estimate.

## 8. Feature Importance

The leading XGBoost features were:

| Feature | Importance |
|---|---:|
| Rolling mean (7 days) | 0.3236 |
| Rolling mean (14 days) | 0.3154 |
| Lag (7 days) | 0.0972 |
| Is weekend | 0.0817 |
| Day of week | 0.0409 |

Recent historical sales patterns were important predictors of future demand.

## 9. Forecasting and Inventory Outputs

The system generates the following files inside `stage6_7_outputs/`:

| File | Description |
|---|---|
| `model_evaluation.csv` | Model performance comparison |
| `test_predictions_2017.csv` | Actual and predicted test sales |
| `evaluation_summary.json` | Evaluation summary |
| `feature_importance.csv` | Model feature importance |
| `demand_forecast_30d.csv` | 30-day demand forecasts |
| `daily_demand_summary_30d.csv` | Daily aggregated demand |
| `inventory_parameters_template.csv` | Editable inventory inputs |
| `inventory_recommendations.csv` | Estimated inventory recommendations |

The prediction file contains 365,000 records:
- Random Forest: 182,500 records
- XGBoost: 182,500 records

No missing actual or predicted sales values were found in the verified prediction file.

**Forecast date limitation:** The historical dataset ends on 2017-12-31, so the generated 30-day forecast starts on 2018-01-01. This is a historical-model demonstration, not a live forecast for the current date.

## 10. Automated Testing and Verification

The Streamlit application test suite was executed using:

```powershell
python -m pytest .\STAGE-8_STREAMLIT_APP\tests -q
```

Latest recorded result:

- Tests passed: 30
- Tests failed: 0
- Warnings: 1

The warning concerns a Starlette deprecation notice involving httpx and the test client. The test suite passed successfully.

Manual dashboard checks included:
- Demand forecast filters and chart updates.
- Forecast CSV download.
- Expected stock adjustments and projections.
- Inventory optimizer filters and downloads.
- Route optimization vehicle capacity settings.
- Model performance metrics and comparison charts.

## 11. Project Limitations

- The forecasting dataset ends on 2017-12-31.
- The generated 30-day forecast covers January 2018.
- Actual current stock must be entered for meaningful inventory order recommendations.
- Lead time of 7 days and service level of 95% are configurable assumptions.
- Dashboard sample inventory values are demonstration data, not live warehouse inventory.
- Route optimization uses sample coordinates and straight-line distances, not actual road distances or live navigation.
- The ERP Integration page documents possible integration methods; a live ERP connection has not been established.
- The project has been prepared for local execution. Cloud deployment has not been verified.

## 12. Installation and Setup

### Step 1 – Clone the repository

```bash
git clone https://github.com/Paritosh1806/Supply-Chain-Optimization-Using-ML.git
```

### Step 2 – Open the project folder

```bash
cd Supply-Chain-Optimization-Using-ML
```

### Step 3 – Create a virtual environment

```bash
python -m venv venv
```

### Step 4 – Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5 – Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6 – Obtain the dataset

Download the Store Item Demand Forecasting Challenge dataset from Kaggle.

Place the original `train.csv` file inside the `dataset/` folder.

Run the Stage 2 and Stage 3 scripts in the appropriate order to prepare the processed dataset before executing the complete workflow.

### Step 7 – Run model evaluation

From the project root:

```bash
python STAGE-6_MODEL_EVALUATION/stage6_evaluation.py
```

### Step 8 – Generate demand forecasts

From the project root:

```bash
python STAGE-7_DEMAND_FORECASTING/stage7_optimizer.py --horizon 30
```

### Step 9 – Launch the Streamlit dashboard

From the project root:

```powershell
cd STAGE-8_STREAMLIT_APP
streamlit run app.py
```

Open the local URL shown in the terminal, normally:

`http://localhost:8501`

### Optional – Run the REST API

From inside `STAGE-8_STREAMLIT_APP/`:

```bash
uvicorn api:app --port 8000
```

If the API is running, its interactive documentation is normally available at:

`http://localhost:8000/docs`

## 13. Repository Structure

```text
SUPPLY_CHAIN_TEAM_PACKAGE_COMBINED/
|
|-- STAGE-2_DATASET_UNDERSTANDING/
|   |-- inspect_dataset.py
|   |-- understand_dataset.py
|   |-- check_dataset_quality.py
|   |-- prepare_dataset.py
|
|-- STAGE-3_DATA_PREPROCESSING/
|   |-- preprocess_data.py
|   |-- verify_processed_data.py
|
|-- STAGE-4_EXPLORATORY_DATA_ANALYSIS/
|   |-- eda_analysis.py
|
|-- STAGE-5_MODEL_TRAINING/
|   |-- train_random_forest.py
|   |-- train_xgboost.py
|
|-- STAGE-6_MODEL_EVALUATION/
|   |-- stage6_evaluation.py
|
|-- STAGE-7_DEMAND_FORECASTING/
|   |-- stage7_optimizer.py
|
|-- STAGE-8_STREAMLIT_APP/
|   |-- app.py
|   |-- api.py
|   |-- views/
|   |-- scm_engine/
|   |-- tests/
|   |-- config/
|   |-- tools/
|   |-- sample_data/
|   |-- data_cache/
|   |-- README_STAGE8.md
|   |-- MODEL_GUIDE.md
|
|-- STAGE-9_DASHBOARD_DEVELOPMENT/
|   |-- screenshots/
|   |-- README_STAGE9.md
|
|-- STAGE-10_FINAL_INTEGRATION_TESTING_DEPLOYMENT/
|   |-- README_STAGE10.md
|
|-- dataset/
|-- prepared_data/
|-- processed_data/
|-- eda_results/
|-- models/
|-- stage6_7_outputs/
|
|-- .gitignore
|-- requirements.txt
|-- DATASET_DOCUMENTATION.txt
|-- INTEGRATION_README.txt
|-- README.md
```

The virtual environment, original dataset CSV files and prepared/processed dataset CSV files are maintained locally and excluded from GitHub. The application sample data and runtime assets are included where required.

## 14. Team Members and Responsibilities

| Team Member | Responsibilities |
|---|---|
| Paritosh | Stage 2 – Dataset Understanding; Stage 3 – Data Preprocessing; Stage 9 – Dashboard Documentation and Verification; Stage 10 – Final Integration Documentation |
| Maanasa | Stage 4 – Exploratory Data Analysis; Stage 5 – Model Training |
| Ganesh | Stage 6 – Model Evaluation; Stage 7 – Demand Forecasting; Stage 8 – Streamlit Application |

## 15. Expected Outcomes and Future Improvements

Expected outcomes:
- Machine Learning-based demand forecasting.
- Identification of historical sales patterns.
- Comparison of forecasting algorithms.
- Forecast-based inventory planning.
- Estimated reorder points and safety stock.
- Interactive decision-support dashboard.
- Improved data-driven supply chain decisions.

Possible future improvements:
- Use updated real-world sales data for current forecasts.
- Connect actual warehouse inventory and supplier lead-time data.
- Integrate with a live ERP system.
- Use real road-distance and traffic information for route planning.
- Deploy the application to a cloud platform.
- Monitor model performance as new sales data becomes available.

## 16. Project Status

The project implementation covers all ten stages, from environment setup through final integration documentation.

The Streamlit application has passed its recorded automated test suite, with 30 tests passing.

The project is prepared for local execution. Live ERP integration, real-time inventory feeds and cloud deployment remain future enhancements.

---

**Project Title:** AI-Based Supply Chain Optimization Using Machine Learning

**GitHub Repository:**
https://github.com/Paritosh1806/Supply-Chain-Optimization-Using-ML
