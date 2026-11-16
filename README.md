# AI-Based Supply Chain Optimization Using Machine Learning

## 1. Project Overview

This project focuses on improving supply chain operations through Machine Learning, particularly by forecasting product demand using historical sales data.

The system uses historical store-level and item-level sales information to predict future demand. These predictions can help businesses make better inventory planning and stock management decisions.

Two Machine Learning algorithms are implemented and compared:
- Random Forest Regressor
- XGBoost Regressor

## 2. Problem Statement

Traditional supply chain management often faces challenges such as inaccurate demand forecasting, excess inventory, stock shortages, and inefficient inventory planning.

This project aims to address these challenges by developing a Machine Learning-based demand forecasting system that analyzes historical sales patterns and predicts future product demand.

## 3. Project Objectives

- Analyze historical sales data.
- Perform data cleaning and preprocessing.
- Generate useful features for demand forecasting.
- Perform Exploratory Data Analysis (EDA).
- Train Random Forest and XGBoost models.
- Compare model performance using evaluation metrics.
- Support better inventory planning through demand predictions.

## 4. Dataset Information

**Dataset:** Store Item Demand Forecasting Dataset

**Source:** Kaggle – Store Item Demand Forecasting Challenge

**Original file:** `train.csv`

**Processed dataset:** `processed_supply_chain_data.csv`

**Dataset dimensions:**
- Rows: 898,000
- Columns: 17

The processed dataset includes:
- Date
- Store
- Item
- Sales
- Calendar-based features
- Lag features
- Rolling mean features

The original and processed CSV datasets are excluded from this GitHub repository to avoid uploading large data files. They are maintained locally.

## 5. Technologies and Tools

- Python 3.11
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Jupyter Notebook
- Visual Studio Code
- Git and GitHub

## 6. Project Implementation

### Stage 2 – Dataset Collection and Understanding
- Collected the Store Item Demand Forecasting dataset.
- Inspected the dataset structure.
- Examined columns, data types, and data quality.

### Stage 3 – Data Preprocessing and Feature Engineering
- Processed the original dataset.
- Generated date-based features.
- Created lag features.
- Created rolling mean features.
- Prepared the final dataset for Machine Learning.

### Stage 4 – Exploratory Data Analysis
Performed analyses including:
- Daily sales analysis
- Monthly sales analysis
- Yearly sales analysis
- Store-wise sales analysis
- Product-wise sales analysis
- Weekday and weekend sales comparison
- Sales distribution analysis
- Correlation analysis

Generated visualizations are available in the `eda_results/` folder.

### Stage 5 – Machine Learning Model Development
Implemented and trained:
1. Random Forest Regressor
2. XGBoost Regressor

Model performance was evaluated using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

Trained models and comparison results are stored in the `models/` folder.

### Stages 6 and 7
Implementation and integration are in progress.

## 7. Model Performance

Preliminary validation results:

| Evaluation Metric | Random Forest | XGBoost |
|---|---:|---:|
| MAE | 6.2345 | 6.0715 |
| RMSE | 8.1443 | 7.9271 |
| R² Score | 0.9284 | 0.9322 |

XGBoost currently shows slightly better validation performance.

**Note:** A final comparison on the same held-out test dataset is still pending.

Random Forest test results:

- MAE: 6.4162
- RMSE: 8.4072
- R² Score: 0.9290

## 8. Repository Structure

```text
## 8. Repository Structure

```text
AI-Based-Supply-Chain-Optimization/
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
├── eda_results/
├── models/
├── dataset/
├── prepared_data/
├── processed_data/
│
├── .gitignore
├── README.md
├── DATASET_DOCUMENTATION.txt
└── INTEGRATION_README.txt
```
```

## 9. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/Paritosh1806/AI-Based-Supply-Chain-Optimization.git
```

### Step 2: Open the project folder

```bash
cd AI-Based-Supply-Chain-Optimization
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib streamlit jupyter
```

### Step 6: Obtain the dataset

Download the Store Item Demand Forecasting dataset from Kaggle and place the original `train.csv` file in the `dataset/` folder.

The dataset must be processed before running the complete Machine Learning workflow.

## 10. Team Members

| Team Member | Responsibilities |
|---|---|
| Paritosh | Stage 2 – Dataset Understanding; Stage 3 – Preprocessing and Feature Engineering |
| Maanasa | Stage 4 – Exploratory Data Analysis; Stage 5 – Model Development |
| Ganesh | Stage 6 and Stage 7 – Implementation |

## 11. Expected Outcomes

- Accurate demand forecasting using Machine Learning.
- Identification of historical sales patterns.
- Comparison of different forecasting algorithms.
- Better data-driven inventory planning.
- Reduced chances of overstocking and stock shortages through improved demand estimates.

## 12. Project Status

Stages 2–5 have been implemented and integrated into the combined project repository.

Stages 6–7 and final system integration are in progress.

---

**Project:** AI-Based Supply Chain Optimization Using Machine Learning

**Repository:** https://github.com/Paritosh1806/AI-Based-Supply-Chain-Optimization