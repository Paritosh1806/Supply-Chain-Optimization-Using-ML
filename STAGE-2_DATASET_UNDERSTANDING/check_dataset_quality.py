from pathlib import Path
import pandas as pd

# Locate the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the original dataset
DATA_PATH = BASE_DIR / "dataset" / "train.csv"
df = pd.read_csv(DATA_PATH)

print("\n========== DATASET QUALITY REPORT ==========")

# 1. Missing values
print("\n1. MISSING VALUES:")
print(df.isnull().sum())

# 2. Total missing values
print("\n2. TOTAL MISSING VALUES:")
print(df.isnull().sum().sum())

# 3. Duplicate records
print("\n3. DUPLICATE RECORDS:")
print(df.duplicated().sum())

# 4. Negative sales
print("\n4. NEGATIVE SALES RECORDS:")
print((df["sales"] < 0).sum())

# 5. Zero sales
print("\n5. ZERO SALES RECORDS:")
print((df["sales"] == 0).sum())

# 6. Invalid dates
print("\n6. INVALID DATES:")
dates = pd.to_datetime(df["date"], errors="coerce")
print(dates.isnull().sum())

# 7. Unique combinations
print("\n7. UNIQUE DATE-STORE-ITEM COMBINATIONS:")
print(df[["date", "store", "item"]].drop_duplicates().shape[0])

# 8. Final dataset dimensions
print("\n8. FINAL DATASET DIMENSIONS:")
print(df.shape)

print("\n========== QUALITY CHECK COMPLETED ==========")
