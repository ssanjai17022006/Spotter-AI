
import pandas as pd

df = pd.read_csv("data/train_test.csv")

# Convert date into datetime format
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# 1. Date range
print("\n--- DATE RANGE ---")
print("Start:", df["date"].min())
print("End:", df["date"].max())
print("Invalid dates:", df["date"].isna().sum())

# 2. Categorical feature distribution
print("\n--- EQUIPMENT COUNTS ---")
print(df["equipment"].value_counts(dropna=False))

print("\n--- TOP 15 PICKUP CITIES ---")
print(df["pickup"].value_counts().head(15))

print("\n--- TOP 15 DELIVERY CITIES ---")
print(df["delivery"].value_counts().head(15))

# 3. Check invalid numerical values
print("\n--- NON-POSITIVE VALUES ---")
for col in ["distance", "weight", "posted_rate"]:
    print(f"{col}:")
    print("Zero values:", (df[col] == 0).sum())
    print("Negative values:", (df[col] < 0).sum())

# 4. Detailed numerical summary
print("\n--- NUMERICAL SUMMARY ---")
print(
    df[["distance", "weight", "market_index",
        "quote_signal", "posted_rate"]].describe(
        percentiles=[0.01, 0.05, 0.50, 0.95, 0.99]
    ).T
)

# 5. Target rate outlier investigation
print("\n--- POSTED RATE EXTREMES ---")
print(df.nlargest(10, "posted_rate")[
    ["pickup", "delivery", "distance", "equipment",
     "weight", "posted_rate"]
])

# 6. Correlation with target
print("\n--- NUMERICAL CORRELATION WITH POSTED RATE ---")
print(
    df[["distance", "weight", "market_index",
        "quote_signal", "posted_rate"]].corr()["posted_rate"]
    .sort_values(ascending=False)
)
