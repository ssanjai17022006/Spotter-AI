
import pandas as pd

df = pd.read_csv("data/train_test.csv")
df["date"] = pd.to_datetime(df["date"])

# 1. Inspect negative weights
print("\n--- NEGATIVE WEIGHT RECORDS ---")
negative = df[df["weight"] < 0]

print("Count:", len(negative))
print(negative[
    ["pickup", "delivery", "distance",
     "equipment", "weight", "posted_rate"]
].head(20).to_string(index=False))

# 2. Inspect missing weights
print("\n--- MISSING WEIGHT RECORDS ---")
print(df[df["weight"].isna()][
    ["pickup", "delivery", "distance",
     "equipment", "posted_rate"]
].head(10).to_string(index=False))

# 3. Monthly record counts
print("\n--- MONTHLY RECORD COUNTS ---")
print(df.groupby(df["date"].dt.to_period("M")).size())

# 4. Monthly target statistics
print("\n--- MONTHLY POSTED RATE ---")
print(
    df.groupby(df["date"].dt.to_period("M"))["posted_rate"]
    .agg(["count", "mean", "median", "std"])
)

# 5. Monthly distance statistics
print("\n--- MONTHLY DISTANCE ---")
print(
    df.groupby(df["date"].dt.to_period("M"))["distance"]
    .agg(["mean", "median"])
)

# 6. Check extreme target records
print("\n--- EXTREME POSTED RATE RECORDS ---")
print(df.nlargest(15, "posted_rate")[
    ["date", "pickup", "delivery", "distance",
     "equipment", "weight", "posted_rate"]
].to_string(index=False))
