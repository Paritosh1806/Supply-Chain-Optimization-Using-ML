
import pandas as pd

# Load the dataset
df = pd.read_csv("dataset/train.csv")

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
