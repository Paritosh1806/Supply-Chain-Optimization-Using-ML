
import pandas as pd

# Load original dataset
df = pd.read_csv("dataset/train.csv")

# Select required columns
df = df[["date", "store", "item", "sales"]]

# Convert date into datetime format
df["date"] = pd.to_datetime(df["date"])

# Sort records by date, store and item
df = df.sort_values(
    by=["date", "store", "item"]
)

# Reset row numbering
df = df.reset_index(drop=True)

# Create a prepared dataset folder
import os
os.makedirs("prepared_data", exist_ok=True)

# Save prepared dataset
df.to_csv(
    "prepared_data/supply_chain_data.csv",
    index=False
)

print("\nPREPARED DATASET CREATED SUCCESSFULLY!")

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nDATASET SHAPE:")
print(df.shape)

print("\nDATA TYPES:")
print(df.dtypes)

print("\nSAVED FILE:")
print("prepared_data/supply_chain_data.csv")
