
import os
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\nLoading training dataset...")

df = pd.read_csv("data/train_test.csv")

df["date"] = pd.to_datetime(df["date"])

print("Dataset shape:", df.shape)

# ==========================================
# 2. CLEAN INVALID DATA
# ==========================================

print("\nCleaning invalid data...")

# Negative weights are invalid
df.loc[df["weight"] < 0, "weight"] = np.nan

# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

print("\nPerforming feature engineering...")

def prepare_features(data):

    data = data.copy()

    data["date"] = pd.to_datetime(data["date"])

    # Route information
    data["route"] = (
        data["pickup"].astype(str)
        + " -> "
        + data["delivery"].astype(str)
    )

    # Date features
    data["month"] = data["date"].dt.month
    data["day_of_week"] = data["date"].dt.dayofweek
    data["day_of_year"] = data["date"].dt.dayofyear

    # Cyclical date features
    data["day_sin"] = np.sin(
        2 * np.pi * data["day_of_year"] / 365.25
    )

    data["day_cos"] = np.cos(
        2 * np.pi * data["day_of_year"] / 365.25
    )

    return data


df = prepare_features(df)

# ==========================================
# 4. SELECT DECEMBER-AVAILABLE FEATURES
# ==========================================

features = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "route",
    "month",
    "day_of_week",
    "day_of_year",
    "day_sin",
    "day_cos"
]

categorical_features = [
    "pickup",
    "delivery",
    "equipment",
    "route"
]

X = df[features]
y = df["posted_rate"]

# ==========================================
# 5. CHRONOLOGICAL TRAIN/VALIDATION SPLIT
# ==========================================

print("\nSplitting dataset chronologically...")

split_date = pd.Timestamp("2025-09-01")

train_mask = df["date"] < split_date
valid_mask = df["date"] >= split_date

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_valid = X.loc[valid_mask]
y_valid = y.loc[valid_mask]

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
    df.loc[valid_mask, "date"].min(),
    "to",
    df.loc[valid_mask, "date"].max()
)

# ==========================================
# 6. TRAIN CATBOOST MODEL
# ==========================================

print("\nTraining December-compatible CatBoost model...")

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

# ==========================================
# 7. VALIDATION PREDICTIONS
# ==========================================

print("\nGenerating validation predictions...")

predictions = model.predict(X_valid)

# Keep predictions positive
predictions = np.maximum(predictions, 0.01)

# ==========================================
# 8. EVALUATION
# ==========================================

mae = mean_absolute_error(y_valid, predictions)

rmse = np.sqrt(
    mean_squared_error(y_valid, predictions)
)

r2 = r2_score(y_valid, predictions)

median_error = median_absolute_error(
    y_valid,
    predictions
)

print("\n========== DECEMBER-COMPATIBLE MODEL RESULTS ==========")

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")
print(f"Median Absolute Error: {median_error:.2f}")

# ==========================================
# 9. FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance.to_string(index=False))

# ==========================================
# 10. SAVE MODEL AND RESULTS
# ==========================================

os.makedirs("outputs", exist_ok=True)

model.save_model(
    "outputs/catboost_december_model.cbm"
)

importance.to_csv(
    "outputs/december_feature_importance.csv",
    index=False
)

diagnostics = pd.DataFrame({
    "date": df.loc[valid_mask, "date"].values,
    "pickup": df.loc[valid_mask, "pickup"].values,
    "delivery": df.loc[valid_mask, "delivery"].values,
    "distance": df.loc[valid_mask, "distance"].values,
    "actual_rate": y_valid.values,
    "predicted_rate": predictions,
    "absolute_error": np.abs(
        y_valid.values - predictions
    )
})

diagnostics.to_csv(
    "outputs/december_model_diagnostics.csv",
    index=False
)

print("\nModel saved: outputs/catboost_december_model.cbm")
print("Feature importance saved.")
print("Validation diagnostics saved.")

print("\nExperiment completed successfully!")
