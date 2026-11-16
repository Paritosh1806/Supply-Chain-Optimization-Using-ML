
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ==========================================
# STEP 1: SET PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "processed_data"
    / "processed_supply_chain_data.csv"
)

RESULTS_DIR = BASE_DIR / "eda_results"

# Create EDA results folder if it doesn't exist
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# STEP 2: LOAD PROCESSED DATASET
# ==========================================

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["date"]
)

# Display first five records
print("\nFIRST FIVE ROWS:")
print(df.head())

# Display dataset dimensions
print("\nDATASET SHAPE:")
print(df.shape)

# Display column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Display data types
print("\nDATA TYPES:")
print(df.dtypes)

# Display statistical information
print("\nDATASET INFORMATION:")
print(df.describe())

print("\nDATASET LOADED SUCCESSFULLY!")


# STEP 4.3: Descriptive Statistical Analysis

print("\n========== SALES STATISTICS ==========")

print("Total units sold:", df["sales"].sum())

print("Average sales:", df["sales"].mean())

print("Median sales:", df["sales"].median())

print("Maximum sales:", df["sales"].max())

print("Minimum sales:", df["sales"].min())

print("Standard deviation:", df["sales"].std())

print("\nSALES DISTRIBUTION:")
print(df["sales"].describe())

print("\nSTATISTICAL ANALYSIS COMPLETED!")

# STEP 4.4: Product-wise Sales Analysis

product_sales = df.groupby("item")["sales"].sum()

# Sort products by total sales
product_sales = product_sales.sort_values(
    ascending=False
)

print("\n========== PRODUCT-WISE SALES ==========")

print(product_sales)

print("\nTOP 10 SELLING PRODUCTS:")
print(product_sales.head(10))

print("\nBOTTOM 10 SELLING PRODUCTS:")
print(product_sales.tail(10))


# Create product sales graph
plt.figure(figsize=(14, 6))

product_sales.plot(kind="bar")

plt.title("Total Sales by Product")
plt.xlabel("Product ID")
plt.ylabel("Total Units Sold")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "product_sales.png"
)

plt.show()

print("\nPRODUCT ANALYSIS COMPLETED!")

# STEP 4.5: Store-wise Sales Analysis

store_sales = df.groupby("store")["sales"].sum()

store_sales = store_sales.sort_values(
    ascending=False
)

print("\n========== STORE-WISE SALES ==========")

print(store_sales)

print("\nHIGHEST SELLING STORE:")
print(store_sales.idxmax())

print("\nLOWEST SELLING STORE:")
print(store_sales.idxmin())


# Generate graph
plt.figure(figsize=(10, 6))

store_sales.plot(kind="bar")

plt.title("Total Sales by Store")
plt.xlabel("Store ID")
plt.ylabel("Total Units Sold")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "store_sales.png"
)

plt.show()

print("\nSTORE ANALYSIS COMPLETED!")

# STEP 4.6A: Monthly Sales Analysis

monthly_sales = df.groupby("month")["sales"].sum()

print("\n========== MONTHLY SALES ==========")

print(monthly_sales)

plt.figure(figsize=(10, 6))

monthly_sales.plot(kind="line", marker="o")

plt.title("Monthly Sales Trend")

plt.xlabel("Month")

plt.ylabel("Total Units Sold")

plt.xticks(range(1, 13))

plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "monthly_sales.png"
)

plt.show()

# STEP 4.6B: Yearly Sales Analysis

yearly_sales = df.groupby("year")["sales"].sum()

print("\n========== YEARLY SALES ==========")

print(yearly_sales)

plt.figure(figsize=(10, 6))

yearly_sales.plot(kind="line", marker="o")

plt.title("Yearly Sales Trend")

plt.xlabel("Year")

plt.ylabel("Total Units Sold")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "yearly_sales.png"
)

plt.show()

# STEP 4.6C: Daily Total Sales Trend

daily_sales = df.groupby("date")["sales"].sum()

plt.figure(figsize=(15, 6))

daily_sales.plot()

plt.title("Daily Total Sales Trend")

plt.xlabel("Date")

plt.ylabel("Total Units Sold")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "daily_sales.png"
)

plt.show()

print("\nTIME SERIES ANALYSIS COMPLETED!")


# ==========================================
# STEP 4.7: WEEKDAY AND WEEKEND ANALYSIS
# ==========================================

print("\n========== WEEKDAY AND WEEKEND ANALYSIS ==========")

day_type_sales = df.groupby("is_weekend")["sales"].mean()

day_type_sales.index = [
    "Weekday" if x == 0 else "Weekend"
    for x in day_type_sales.index
]

print("\nAVERAGE SALES BY DAY TYPE:")
print(day_type_sales)

print("\nHIGHEST AVERAGE SALES DAY TYPE:")
print(day_type_sales.idxmax())

plt.figure(figsize=(8, 5))

day_type_sales.plot(kind="bar")

plt.title("Average Sales: Weekday vs Weekend")
plt.xlabel("Day Type")
plt.ylabel("Average Sales")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(RESULTS_DIR / "weekday_weekend_sales.png")
plt.show()
plt.close()

print("\nWEEKDAY AND WEEKEND ANALYSIS COMPLETED!")


# ==========================================
# STEP 4.8: SALES DISTRIBUTION ANALYSIS
# ==========================================

print("\n========== SALES DISTRIBUTION ANALYSIS ==========")

print(df["sales"].describe())

plt.figure(figsize=(10, 5))

sns.histplot(df["sales"], bins=30, kde=True)

plt.title("Distribution of Sales")
plt.xlabel("Sales")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(RESULTS_DIR / "sales_distribution.png")
plt.show()
plt.close()

plt.figure(figsize=(10, 5))

sns.boxplot(x=df["sales"])

plt.title("Sales Boxplot")
plt.xlabel("Sales")

plt.tight_layout()

plt.savefig(RESULTS_DIR / "sales_boxplot.png")
plt.show()
plt.close()

print("\nSALES DISTRIBUTION ANALYSIS COMPLETED!")


# ==========================================
# STEP 4.9: CORRELATION ANALYSIS
# ==========================================

print("\n========== CORRELATION ANALYSIS ==========")

correlation = df.select_dtypes(
    include="number"
).corr()

print("\nCORRELATION MATRIX:")
print(correlation)

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()

plt.savefig(RESULTS_DIR / "correlation_heatmap.png")
plt.show()
plt.close()

print("\nCORRELATION ANALYSIS COMPLETED!")

print("\nALL EDA ANALYSES COMPLETED SUCCESSFULLY!")

