from pathlib import Path
import pandas as pd

# Locate the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load original dataset
DATA_PATH = BASE_DIR / "dataset" / "train.csv"
df = pd.read_csv(DATA_PATH)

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

# Create prepared dataset folder
OUTPUT_DIR = BASE_DIR / "prepared_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save prepared dataset
OUTPUT_PATH = OUTPUT_DIR / "supply_chain_data.csv"
df.to_csv(OUTPUT_PATH, index=False)

print("\nPREPARED DATASET CREATED SUCCESSFULLY!")

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nDATASET SHAPE:")
print(df.shape)

print("\nDATA TYPES:")
print(df.dtypes)

print("\nSAVED FILE:")
print(OUTPUT_PATH)