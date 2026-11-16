from pathlib import Path
import pandas as pd

# Locate the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the original dataset
DATA_PATH = BASE_DIR / "dataset" / "train.csv"
df = pd.read_csv(DATA_PATH)

# Convert date column into datetime format
df["date"] = pd.to_datetime(df["date"])

# 1. Date range
print("\n1. DATE RANGE:")
print("Starting date:", df["date"].min())
print("Ending date:", df["date"].max())

# 2. Number of stores
print("\n2. NUMBER OF STORES:")
print(df["store"].nunique())

# 3. Number of products
print("\n3. NUMBER OF PRODUCTS:")
print(df["item"].nunique())

# 4. Total units sold
print("\n4. TOTAL UNITS SOLD:")
print(df["sales"].sum())

# 5. Average sales per record
print("\n5. AVERAGE SALES PER RECORD:")
print(df["sales"].mean())

# 6. Total sales by product
print("\n6. TOTAL SALES BY PRODUCT:")
product_sales = df.groupby("item")["sales"].sum()
print(product_sales.sort_values(ascending=False))

# 7. Highest-selling product
print("\n7. HIGHEST-SELLING PRODUCT:")
print("Product ID:", product_sales.idxmax())
print("Total units sold:", product_sales.max())

# 8. Sales statistics
print("\n8. SALES STATISTICS:")
print(df["sales"].describe())
