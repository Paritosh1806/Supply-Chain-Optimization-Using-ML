# AI-Based Supply Chain Optimization Using Machine Learning

## 1. Project Overview

This project develops a Machine Learning-based demand forecasting and inventory decision-support system.

It analyzes historical store-level and item-level sales data to predict future product demand. These predictions can help businesses make informed inventory planning and stock management decisions.

The project implements and compares two Machine Learning algorithms:

- Random Forest Regressor
- XGBoost Regressor

The system also generates future demand forecasts and inventory recommendations based on configurable inventory parameters.

## 2. Problem Statement

Traditional supply chain management faces challenges such as inaccurate demand forecasting, excess inventory, stock shortages, and inefficient inventory planning.

This project aims to address these challenges by developing a Machine Learning-based system that analyzes historical sales patterns, forecasts future demand, evaluates prediction performance, and supports inventory planning.

## 3. Project Objectives

- Analyze historical sales data.
- Perform data cleaning and preprocessing.
- Generate useful features for demand forecasting.
- Perform Exploratory Data Analysis (EDA).
- Train Random Forest and XGBoost models.
- Evaluate and compare model performance.
- Generate future demand forecasts.
- Calculate estimated inventory reorder points.
- Support data-driven inventory planning.

## 4. Dataset Information

**Dataset:** Store Item Demand Forecasting Dataset  
**Source:** Kaggle - Store Item Demand Forecasting Challenge  
**Original file:** `train.csv`

**Processed dataset dimensions:**
- Rows: 898,000
- Columns: 17
- Stores: 10
- Items: 50
- Store-item combinations: 500

The processed dataset contains:
- Date
- Store
- Item
- Sales
- Calendar-based features
- Lag features
- Rolling mean features

The original and processed datasets are maintained locally and excluded from GitHub.

## 5. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning pipelines and evaluation |
| XGBoost | Gradient boosting model |
| Joblib | Saving and loading trained models |
| Streamlit | Planned interactive dashboard |
| Jupyter Notebook | Data exploration |
| VS Code | Development environment |
| Git and GitHub | Version control and collaboration |

## 6. Project Implementation

### Stage 2 - Dataset Understanding

- Collected the Store Item Demand Forecasting dataset.
- Inspected the dataset structure and dimensions.
- Examined columns and data types.
- Checked missing values and duplicate records.
- Prepared the dataset for subsequent processing.

### Stage 3 - Data Preprocessing and Feature Engineering

- Processed the original dataset.
- Generated date-based features.
- Created lag features (1, 7 and 30 days).
- Created rolling mean features (7, 14 and 30 days).
- Prepared the final dataset for Machine Learning.

Final processed dataset: 898,000 rows and 17 columns.

### Stage 4 - Exploratory Data Analysis

Performed:
- Daily sales analysis.
- Monthly and yearly sales analysis.
- Store-wise sales analysis.
- Item-wise sales analysis.
- Weekday and weekend sales comparison.
- Sales distribution analysis.
- Correlation analysis.

Generated visualizations and reports are available in `eda_results/`.

### Stage 5 - Machine Learning Model Training

Implemented and trained:

1. Random Forest Regressor.
2. XGBoost Regressor.

Evaluated using:
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- R-squared (R²).

Trained models are stored in `models/`.

### Stage 6 - Model Evaluation and Comparison

- Evaluated both trained models using chronological validation and test datasets.
- Used 2016 data for validation and model selection.
- Used 2017 data for final held-out testing.
- Compared Random Forest and XGBoost.
- Evaluated against a seasonal-naive baseline using sales from seven days earlier.
- Generated feature importance and prediction reports.

Evaluation outputs are stored in `stage6_7_outputs/`.

### Stage 7 - Demand Forecasting and Inventory Decision Support

- Loaded the trained XGBoost model.
- Generated recursive demand forecasts for the next 30 days.
- Forecasted demand for all 500 store-item combinations.
- Generated daily demand summaries.
- Created an editable inventory parameter template.
- Calculated estimated safety stock and reorder points.
- Generated inventory recommendations.

The 30-day forecasting process generated 15,000 forecast records.

**Inventory assumptions:** The dataset does not contain actual inventory quantities or supplier lead times. The initial inventory template uses an editable 7-day lead time and 95% service level. Actual stock quantities must be entered before calculating actionable order quantities.

## 7. Model Performance

### Validation Results (2016)

| Evaluation Metric | Random Forest | XGBoost |
|---|---:|---:|
| MAE | 6.2345 | 6.0715 |
| RMSE | 8.1443 | 7.9271 |
| R² | 0.9284 | 0.9322 |

### Final Test Results (2017)

| Evaluation Metric | Random Forest | XGBoost |
|---|---:|---:|
| MAE | 6.4162 | 6.2485 |
| RMSE | 8.4072 | 8.1990 |
| R² | 0.9290 | 0.9325 |

XGBoost achieved better performance than Random Forest on both validation and test datasets.

Both trained models also outperformed the seasonal-naive baseline.

## 8. Forecasting and Inventory Outputs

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

## 9. Repository Structure

```text
SUPPLY_CHAIN_TEAM_PACKAGE_COMBINED/
│
├── STAGE-2_DATASET_UNDERSTANDING/
│   ├── inspect_dataset.py
│   ├── understand_dataset.py
│   ├── check_dataset_quality.py
│   └── prepare_dataset.py
│
├── STAGE-3_DATA_PREPROCESSING/
│   ├── preprocess_data.py
│   └── verify_processed_data.py
│
├── STAGE-4_EXPLORATORY_DATA_ANALYSIS/
│   └── eda_analysis.py
│
├── STAGE-5_MODEL_TRAINING/
│   ├── train_random_forest.py
│   └── train_xgboost.py
│
├── STAGE-6_MODEL_EVALUATION/
│   └── stage6_evaluation.py
│
├── STAGE-7_DEMAND_FORECASTING/
│   └── stage7_optimizer.py
│
├── dataset/
├── prepared_data/
├── processed_data/
├── eda_results/
├── models/
├── stage6_7_outputs/
│
├── .gitignore
├── README.md
├── DATASET_DOCUMENTATION.txt
└── INTEGRATION_README.txt
```

Dataset CSV files and virtual environments are excluded from the repository.

## 10. Installation and Setup

### Step 1 - Clone the repository

```bash
git clone https://github.com/Paritosh1806/Supply-Chain-Optimization-Using-ML.git
```

### Step 2 - Open the project folder

```bash
cd Supply-Chain-Optimization-Using-ML
```

### Step 3 - Create a virtual environment

```bash
python -m venv venv
```

### Step 4 - Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5 - Install required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib streamlit jupyter
```

### Step 6 - Obtain the dataset

Download the Store Item Demand Forecasting dataset from Kaggle.

Place the original `train.csv` inside the `dataset/` folder.

Run the Stage 2 and Stage 3 scripts to prepare the processed dataset before executing the complete workflow.

### Step 7 - Execute Stage 6

```bash
python STAGE-6_MODEL_EVALUATION/stage6_evaluation.py
```

### Step 8 - Execute Stage 7

```bash
python STAGE-7_DEMAND_FORECASTING/stage7_optimizer.py --horizon 30
```

## 11. Team Members and Responsibilities

| Team Member | Responsibilities |
|---|---|
| Paritosh | Stage 2 - Dataset Understanding; Stage 3 - Data Preprocessing and Feature Engineering |
| Maanasa | Stage 4 - Exploratory Data Analysis; Stage 5 - Model Training |
| Ganesh | Stage 6 - Model Evaluation; Stage 7 - Demand Forecasting and Inventory Decision Support |

## 12. Project Status and Future Work

**Completed and integrated:** Stages 2, 3, 4, 5, 6 and 7.

Future development:
- Stage 8 - Extended inventory planning and optimization.
- Stage 9 - Interactive dashboard development.
- Stage 10 - Final system integration, testing and deployment.

## 13. Expected Outcomes

- Machine Learning-based demand forecasting.
- Identification of historical sales patterns.
- Comparison of forecasting algorithms.
- Forecast-based inventory planning.
- Estimated reorder points and safety stock.
- Improved data-driven supply chain decisions.

---

**Project Title:** AI-Based Supply Chain Optimization Using Machine Learning

**GitHub Repository:** https://github.com/Paritosh1806/Supply-Chain-Optimization-Using-ML
