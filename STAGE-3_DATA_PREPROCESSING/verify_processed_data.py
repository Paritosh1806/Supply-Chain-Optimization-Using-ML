from pathlib import Path
import pandas as pd

# Locate the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# STEP 1: Load the final processed dataset
DATA_PATH = BASE_DIR / "processed_data" / "processed_supply_chain_data.csv"

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["date"]
)

# STEP 2: Check dataset dimensions
print("\n1. DATASET DIMENSIONS")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# STEP 3: Check missing values
print("\n2. MISSING VALUES")
print(df.isnull().sum().sum())

# STEP 4: Check duplicate records
print("\n3. DUPLICATE RECORDS")
print(
    df.duplicated(
        subset=["date", "store", "item"]
    ).sum()
)

# STEP 5: Check number of stores and items
print("\n4. STORE AND ITEM INFORMATION")
print("Number of stores:", df["store"].nunique())
print("Number of items:", df["item"].nunique())

# STEP 6: Check store-item combinations
print(
    "Store-item combinations:",
    df.groupby(["store", "item"]).ngroups
)

# STEP 7: Check records per store-item combination
records_per_group = df.groupby(
    ["store", "item"]
).size()

print("\n5. RECORDS PER STORE-ITEM COMBINATION")
print("Minimum records:", records_per_group.min())
print("Maximum records:", records_per_group.max())

# STEP 8: Check date range
print("\n6. DATE RANGE")
print("Start date:", df["date"].min())
print("End date:", df["date"].max())

# STEP 9: Final verification
if (
    df.shape == (898000, 17)
    and df.isnull().sum().sum() == 0
    and df.duplicated(
        subset=["date", "store", "item"]
    ).sum() == 0
    and df["store"].nunique() == 10
    and df["item"].nunique() == 50
    and records_per_group.min() == 1796
    and records_per_group.max() == 1796
):
    print("ALL CHECKS PASSED!")
    print("STAGE 3 COMPLETED SUCCESSFULLY!")

else:
    print("SOME CHECKS FAILED. PLEASE REVIEW THE RESULTS.")