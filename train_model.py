import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

folder = Path(__file__).parent

# Load the latest synthetic dataset
df = pd.read_csv(folder / "transformer_guard_synthetic_dataset_v2.csv")

# Select input features
features = [
    "age_years",
    "load_percent",
    "oil_temperature_c",
    "ambient_temperature_c",
    "voltage_deviation_percent",
    "overload_hours_last_30d",
    "maintenance_count_last_12m",
    "load_change_from_previous_month_pct_points",
    "oil_temp_change_from_previous_month_c"
]

X = df[features]
y = df["simulated_failure_within_next_90d"]
groups = df["transformer_id"]

# Split by transformer ID to avoid mixing the same
# transformer into training and testing
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_index]
X_test = X.iloc[test_index]
y_train = y.iloc[train_index]
y_test = y.iloc[test_index]

# Train the model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate the model
predictions = model.predict(X_test)

print("\nTRANSFORMER GUARD - MODEL EVALUATION")
print("------------------------------------")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nAccuracy:")
print(round(accuracy_score(y_test, predictions), 3))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save the model and feature names
joblib.dump(
    {
        "model": model,
        "features": features,
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": cm
    },
    folder / "transformer_guard_model.pkl"
)

print("\nModel saved successfully!")
# Show feature importance
importance = model.feature_importances_

importance_df = pd.DataFrame({
    "Parameter": features,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance_df.to_string(index=False))