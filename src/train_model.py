
import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error
)


# =====================================================
# 1. LOAD DATASET
# =====================================================

print("\nLoading training dataset...")

df = pd.read_csv("data/train_test.csv")

df["date"] = pd.to_datetime(df["date"], errors="coerce")

print("Dataset shape:", df.shape)


# =====================================================
# 2. DATA CLEANING
# =====================================================

print("\nCleaning invalid data...")

# Convert negative weights into missing values
df.loc[df["weight"] < 0, "weight"] = np.nan

print("Missing weights after cleaning:", df["weight"].isna().sum())
print("Missing market index:", df["market_index"].isna().sum())


# =====================================================
# 3. FEATURE ENGINEERING
# =====================================================

print("\nPerforming feature engineering...")

# Route feature
df["route"] = df["pickup"] + " -> " + df["delivery"]

# Date features
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_year"] = df["date"].dt.dayofyear

# Cyclical date features
df["day_sin"] = np.sin(
    2 * np.pi * df["day_of_year"] / 365.25
)

df["day_cos"] = np.cos(
    2 * np.pi * df["day_of_year"] / 365.25
)


# =====================================================
# 4. DEFINE FEATURES AND TARGET
# =====================================================

target = "posted_rate"

categorical_features = [
    "pickup",
    "delivery",
    "equipment",
    "route"
]

excluded_features = [
    "load_id",
    "date",
    target
]

features = [
    col for col in df.columns
    if col not in excluded_features
]

X = df[features].copy()
y = df[target].copy()

# Ensure categorical columns are strings
for col in categorical_features:
    X[col] = X[col].fillna("Unknown").astype(str)


# =====================================================
# 5. CHRONOLOGICAL TRAIN-VALIDATION SPLIT
# =====================================================

print("\nSplitting dataset chronologically...")

train_mask = df["date"] < "2025-09-01"

X_train = X.loc[train_mask].copy()
y_train = y.loc[train_mask].copy()

X_valid = X.loc[~train_mask].copy()
y_valid = y.loc[~train_mask].copy()

print("Training records:", len(X_train))
print("Validation records:", len(X_valid))

print(
    "Training period:",
    df.loc[train_mask, "date"].min(),
    "to",
    df.loc[train_mask, "date"].max()
)

print(
    "Validation period:",
    df.loc[~train_mask, "date"].min(),
    "to",
    df.loc[~train_mask, "date"].max()
)


# =====================================================
# 6. TRAIN CATBOOST MODEL
# =====================================================

print("\nTraining CatBoost Regressor...")

model = CatBoostRegressor(
    iterations=1500,
    depth=8,
    learning_rate=0.04,
    loss_function="RMSE",
    eval_metric="MAE",
    random_seed=42,
    verbose=100,
    allow_writing_files=False
)

model.fit(
    X_train,
    y_train,
    cat_features=categorical_features,
    eval_set=(X_valid, y_valid),
    early_stopping_rounds=100
)


# =====================================================
# 7. VALIDATION PREDICTIONS
# =====================================================

print("\nGenerating validation predictions...")

predictions = model.predict(X_valid)

# Freight rates must be positive.
predictions = np.maximum(predictions, 0.01)


# =====================================================
# 8. MODEL EVALUATION
# =====================================================

mae = mean_absolute_error(y_valid, predictions)

rmse = np.sqrt(
    mean_squared_error(y_valid, predictions)
)

r2 = r2_score(y_valid, predictions)

median_ae = median_absolute_error(
    y_valid,
    predictions
)

print("\n========== VALIDATION RESULTS ==========")

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")
print(f"Median Absolute Error: {median_ae:.2f}")


# =====================================================
# 9. FEATURE IMPORTANCE
# =====================================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")

print(importance.to_string(index=False))

importance.to_csv(
    "outputs/feature_importance.csv",
    index=False
)


# =====================================================
# 10. PREDICTION DIAGNOSTICS
# =====================================================

print("\nGenerating prediction diagnostics...")

diagnostics = pd.DataFrame({
    "date": df.loc[~train_mask, "date"].values,
    "pickup": df.loc[~train_mask, "pickup"].values,
    "delivery": df.loc[~train_mask, "delivery"].values,
    "distance": df.loc[~train_mask, "distance"].values,
    "actual_rate": y_valid.values,
    "predicted_rate": predictions
})

# Calculate prediction errors
diagnostics["error"] = (
    diagnostics["actual_rate"] -
    diagnostics["predicted_rate"]
)

diagnostics["absolute_error"] = (
    diagnostics["error"].abs()
)

# Save diagnostics
diagnostics.to_csv(
    "outputs/validation_diagnostics.csv",
    index=False
)


# =====================================================
# 11. ERROR DISTRIBUTION
# =====================================================

print("\n========== ERROR DISTRIBUTION ==========")

print(
    diagnostics["absolute_error"].describe(
        percentiles=[
            0.50,
            0.75,
            0.90,
            0.95,
            0.99
        ]
    )
)


# =====================================================
# 12. TOP 15 LARGEST PREDICTION ERRORS
# =====================================================

print("\n========== TOP 15 LARGEST ERRORS ==========")

largest_errors = diagnostics.nlargest(
    15,
    "absolute_error"
)

print(
    largest_errors[
        [
            "date",
            "pickup",
            "delivery",
            "distance",
            "actual_rate",
            "predicted_rate",
            "error"
        ]
    ].to_string(index=False)
)


# =====================================================
# 13. MONTHLY VALIDATION PERFORMANCE
# =====================================================

print("\n========== MONTHLY VALIDATION PERFORMANCE ==========")

diagnostics["month"] = diagnostics["date"].dt.month

monthly_performance = diagnostics.groupby("month").apply(
    lambda group: pd.Series({
        "records": len(group),
        "MAE": group["absolute_error"].mean(),
        "RMSE": np.sqrt(
            np.mean(group["error"] ** 2)
        )
    }),
    include_groups=False
)

print(monthly_performance)

monthly_performance.to_csv(
    "outputs/monthly_validation_performance.csv"
)


# =====================================================
# 14. PERFORMANCE BY RATE RANGE
# =====================================================

print("\n========== PERFORMANCE BY RATE RANGE ==========")

diagnostics["rate_range"] = pd.cut(
    diagnostics["actual_rate"],
    bins=[
        0,
        1000,
        2000,
        3000,
        5000,
        float("inf")
    ],
    labels=[
        "Below 1000",
        "1000-2000",
        "2000-3000",
        "3000-5000",
        "Above 5000"
    ]
)

rate_performance = diagnostics.groupby(
    "rate_range",
    observed=True
)["absolute_error"].agg(
    ["count", "mean", "median"]
)

print(rate_performance)

rate_performance.to_csv(
    "outputs/rate_range_performance.csv"
)


# =====================================================
# 15. SAVE TRAINED MODEL
# =====================================================

model.save_model(
    "outputs/catboost_model.cbm"
)

print("\n========== COMPLETED ==========")

print("Model saved: outputs/catboost_model.cbm")
print("Feature importance saved.")
print("Validation diagnostics saved.")
print("Monthly performance saved.")
print("Rate-range performance saved.")

print("\nAll operations completed successfully!")
