
from pathlib import Path
import pandas as pd

# Locate the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the original dataset
DATA_PATH = BASE_DIR / "dataset" / "train.csv"
df = pd.read_csv(DATA_PATH)

# Display first 5 records
print("\nFIRST 5 ROWS:")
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

# Display basic information
print("\nDATASET INFORMATION:")
df.info()

