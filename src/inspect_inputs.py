
import pandas as pd

files = {
    "Training": "data/train_test.csv",
    "Validation": "data/validation.csv",
    "Prediction template": "data/validation_predictions_template.csv",
    "December": "data/december_chart_inputs.csv"
}

datasets = {}

for name, path in files.items():
    print("\n" + "=" * 60)
    print(name.upper())
    print("=" * 60)

    df = pd.read_csv(path)
    datasets[name] = df

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nFirst 2 rows:")
    print(df.head(2).to_string(index=False))

# Compare feature availability
print("\n" + "=" * 60)
print("FEATURE AVAILABILITY")
print("=" * 60)

for name, df in datasets.items():
    print(f"\n{name}:")
    print(df.columns.tolist())

# Investigate unusually high training rates
train = datasets["Training"]

print("\n" + "=" * 60)
print("HIGH-RATE TRAINING RECORDS")
print("=" * 60)

print(
    train.nlargest(15, "posted_rate")[
        ["date", "pickup", "delivery", "distance",
         "equipment", "weight", "posted_rate"]
    ].to_string(index=False)
)

print("\nTarget percentiles:")
print(
    train["posted_rate"].quantile(
        [0.50, 0.90, 0.95, 0.99, 0.995, 0.999, 1.00]
    )
)
