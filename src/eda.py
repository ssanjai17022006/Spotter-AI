
import pandas as pd

# Load the training dataset
df = pd.read_csv("data/train_test.csv")

# 1. Dataset dimensions
print("\n--- DATASET SHAPE ---")
print(df.shape)

# 2. Column names
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

# 3. Data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

# 4. Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 5. Duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# 6. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe(include="all").T)

# 7. Target variable
print("\n--- TARGET VARIABLE: posted_rate ---")
print(df["posted_rate"].describe())
