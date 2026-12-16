
import os
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor

# ==========================================
# CONFIGURATION
# ==========================================

os.makedirs("outputs", exist_ok=True)

FULL_FEATURES = [
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "market_index",
    "quote_signal",
    "route",
    "month",
    "day_of_week",
    "day_of_year",
    "day_sin",
    "day_cos"
]

REDUCED_FEATURES = [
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

CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment",
    "route"
]

# ==========================================
# FEATURE ENGINEERING
# ==========================================

def prepare_features(data):

    data = data.copy()

    data["date"] = pd.to_datetime(data["date"])

    # Invalid negative weights become missing
    data.loc[data["weight"] < 0, "weight"] = np.nan

    # Route feature
    data["route"] = (
        data["pickup"].astype(str)
        + " -> "
        + data["delivery"].astype(str)
    )

    # Date features
    data["month"] = data["date"].dt.month
    data["day_of_week"] = data["date"].dt.dayofweek
    data["day_of_year"] = data["date"].dt.dayofyear

    data["day_sin"] = np.sin(
        2 * np.pi * data["day_of_year"] / 365.25
    )

    data["day_cos"] = np.cos(
        2 * np.pi * data["day_of_year"] / 365.25
    )

    return data


# ==========================================
# LOAD TRAINING DATA
# ==========================================

print("\nLoading labelled training data...")

train = pd.read_csv("data/train_test.csv")

train = prepare_features(train)

y_train = train["posted_rate"]

print("Training records:", len(train))

# ==========================================
# TRAIN FULL-FEATURE MODEL
# ==========================================

print("\nTraining final full-feature model...")

full_model = CatBoostRegressor(
    iterations=202,
    depth=8,
    learning_rate=0.04,
    loss_function="RMSE",
    random_seed=42,
    verbose=False,
    allow_writing_files=False
)

full_model.fit(
    train[FULL_FEATURES],
    y_train,
    cat_features=CATEGORICAL_FEATURES
)

full_model.save_model(
    "outputs/final_full_model.cbm"
)

print("Full-feature model trained and saved.")

# ==========================================
# TRAIN DECEMBER-COMPATIBLE MODEL
# ==========================================

print("\nTraining final December-compatible model...")

december_model = CatBoostRegressor(
    iterations=269,
    depth=8,
    learning_rate=0.04,
    loss_function="RMSE",
    random_seed=42,
    verbose=False,
    allow_writing_files=False
)

december_model.fit(
    train[REDUCED_FEATURES],
    y_train,
    cat_features=CATEGORICAL_FEATURES
)

december_model.save_model(
    "outputs/final_december_model.cbm"
)

print("December-compatible model trained and saved.")

# ==========================================
# GENERATE VALIDATION PREDICTIONS
# ==========================================

print("\nGenerating 12,000 validation predictions...")

validation = pd.read_csv("data/validation.csv")

template = pd.read_csv(
    "data/validation_predictions_template.csv"
)

validation_features = prepare_features(validation)

validation_predictions = full_model.predict(
    validation_features[FULL_FEATURES]
)

validation_predictions = np.maximum(
    validation_predictions,
    0.01
)

prediction_table = pd.DataFrame({
    "load_id": validation["load_id"],
    "predicted_rate": validation_predictions
})

# Preserve template order and verify every ID
if template["load_id"].duplicated().any():
    raise ValueError("Duplicate load_id in prediction template.")

if prediction_table["load_id"].duplicated().any():
    raise ValueError("Duplicate load_id in validation data.")

if set(template["load_id"]) != set(prediction_table["load_id"]):
    raise ValueError("Validation IDs do not match template IDs.")

validation_output = template[["load_id"]].merge(
    prediction_table,
    on="load_id",
    how="left",
    validate="one_to_one",
    sort=False
)

if validation_output["predicted_rate"].isna().any():
    raise ValueError("Some validation predictions are missing.")

if not np.isfinite(
    validation_output["predicted_rate"]
).all():
    raise ValueError("Non-finite validation predictions found.")

validation_output.to_csv(
    "validation_predictions.csv",
    index=False
)

print("Saved: validation_predictions.csv")
print("Validation prediction rows:", len(validation_output))

# ==========================================
# GENERATE DECEMBER PREDICTIONS
# ==========================================

print("\nGenerating December predictions...")

december = pd.read_csv(
    "data/december_chart_inputs.csv"
)

december_features = prepare_features(december)

december_predictions = december_model.predict(
    december_features[REDUCED_FEATURES]
)

december_predictions = np.maximum(
    december_predictions,
    0.01
)

# Preserve original seven columns and their order
december_output = december.copy()

december_output["predicted_rate"] = december_predictions

expected_columns = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate"
]

december_output = december_output[expected_columns]

if len(december_output) != 31:
    raise ValueError("December output must contain 31 rows.")

if december_output["date"].nunique() != 31:
    raise ValueError("December output must contain 31 unique dates.")

if not np.isfinite(
    december_output["predicted_rate"]
).all():
    raise ValueError("Non-finite December predictions found.")

if (december_output["predicted_rate"] <= 0).any():
    raise ValueError("December predictions must be positive.")

december_output.to_csv(
    "outputs/december_chart_predictions.csv",
    index=False
)

print("Saved: outputs/december_chart_predictions.csv")
print("December prediction rows:", len(december_output))

# ==========================================
# SUMMARY
# ==========================================

print("\n========== FINAL PREDICTION SUMMARY ==========")

print("Validation predictions:", len(validation_output))
print("December predictions:", len(december_output))

print("\nValidation prediction statistics:")
print(validation_output["predicted_rate"].describe())

print("\nDecember predictions:")
print(
    december_output[
        ["date", "predicted_rate"]
    ].to_string(index=False)
)

print("\n========== COMPLETED SUCCESSFULLY ==========")
