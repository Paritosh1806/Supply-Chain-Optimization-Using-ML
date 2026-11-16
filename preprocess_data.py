
import pandas as pd

# STEP 1: Load the prepared dataset
df = pd.read_csv("prepared_data/supply_chain_data.csv")

# STEP 2: Display the first 5 records
print("\nFIRST 5 ROWS:")
print(df.head())

# STEP 3: Display dataset dimensions
print("\nDATASET SHAPE:")
print(df.shape)

# STEP 4: Display column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# STEP 5: Display data types
print("\nDATA TYPES:")
print(df.dtypes)

# STEP 6: Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# STEP 7: Check date range
df["date"] = pd.to_datetime(df["date"])
# STEP 8: Sort data by store, item and date
df = df.sort_values(by=["store", "item", "date"])

# STEP 9: Reset row index
df = df.reset_index(drop=True)

print("\nSORTED DATASET:")
print(df.head(10))

print("\nSORTING COMPLETED SUCCESSFULLY!")

# STEP 10: Extract date-based features

df["year"] = df["date"].dt.year

df["month"] = df["date"].dt.month

df["day"] = df["date"].dt.day

df["day_of_week"] = df["date"].dt.dayofweek

df["day_of_year"] = df["date"].dt.dayofyear

df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)


# STEP 11: Display the new features

print("\nDATASET WITH DATE-BASED FEATURES:")

print(df[[
    "date",
    "store",
    "item",
    "sales",
    "year",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "week_of_year",
    "is_weekend"
]].head(10))

print("\nDATE-BASED FEATURES CREATED SUCCESSFULLY!")

# STEP 12: Create lag features

df["lag_1"] = df.groupby(["store", "item"])["sales"].shift(1)

df["lag_7"] = df.groupby(["store", "item"])["sales"].shift(7)

df["lag_30"] = df.groupby(["store", "item"])["sales"].shift(30)


# STEP 13: Display lag features

print("\nDATASET WITH LAG FEATURES:")

print(df[[
    "date",
    "store",
    "item",
    "sales",
    "lag_1",
    "lag_7",
    "lag_30"
]].head(35))

print("\nLAG FEATURES CREATED SUCCESSFULLY!")

# STEP 14: Create rolling average features

df["rolling_mean_7"] = (
    df.groupby(["store", "item"])["sales"]
    .transform(lambda x: x.shift(1).rolling(window=7).mean())
)

df["rolling_mean_14"] = (
    df.groupby(["store", "item"])["sales"]
    .transform(lambda x: x.shift(1).rolling(window=14).mean())
)

df["rolling_mean_30"] = (
    df.groupby(["store", "item"])["sales"]
    .transform(lambda x: x.shift(1).rolling(window=30).mean())
)


# STEP 15: Display rolling average features

print("\nDATASET WITH ROLLING AVERAGE FEATURES:")

print(df[[
    "date",
    "store",
    "item",
    "sales",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_30"
]].iloc[28:40])

print("\nROLLING AVERAGE FEATURES CREATED SUCCESSFULLY!")

# STEP 16: Check missing values before handling them

print("\nMISSING VALUES BEFORE CLEANING:")

print(df.isnull().sum())


# STEP 17: Remove rows with missing feature values

initial_rows = len(df)

df = df.dropna().reset_index(drop=True)

remaining_rows = len(df)

removed_rows = initial_rows - remaining_rows


# STEP 18: Display cleaning results

print("\nMISSING VALUES AFTER CLEANING:")

print(df.isnull().sum())

print("\nDATA CLEANING SUMMARY:")
print("Original rows:", initial_rows)
print("Remaining rows:", remaining_rows)
print("Removed rows:", removed_rows)

print("\nMISSING VALUES HANDLED SUCCESSFULLY!")

# STEP 19: Save the final processed dataset

import os

os.makedirs("processed_data", exist_ok=True)

output_path = "processed_data/processed_supply_chain_data.csv"

df.to_csv(output_path, index=False)


# STEP 20: Display final dataset information

print("\nFINAL PROCESSED DATASET:")
print("Total rows:", df.shape[0])
print("Total columns:", df.shape[1])

print("\nFINAL COLUMN NAMES:")
print(df.columns.tolist())

print("\nFIRST 5 ROWS OF FINAL DATASET:")
print(df.head())

print("\nFINAL DATASET SAVED SUCCESSFULLY!")
print("File location:", output_path)






print("\nDATE RANGE:")
print("Start Date:", df["date"].min())
print("End Date:", df["date"].max())

print("\nDATASET LOADED AND VERIFIED SUCCESSFULLY!")
