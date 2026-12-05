import pandas as pd
from pathlib import Path

folder = Path(__file__).parent

# Find the existing dataset
possible_files = [
    "transformer_guard_synthetic_dataset.csv",
    "transformer_guide_synthetic_dataset.csv"
]

source_file = next(
    (folder / name for name in possible_files if (folder / name).exists()),
    None
)

if source_file is None:
    raise FileNotFoundError("Could not find the original CSV dataset.")

df = pd.read_csv(source_file)

# Calculate a demonstration risk score using relative rankings
features = {
    "age_years": 0.10,
    "load_percent": 0.25,
    "oil_temperature_c": 0.25,
    "voltage_deviation_percent": 0.15,
    "overload_hours_last_30d": 0.25
}

risk_score = 0

for column, weight in features.items():
    values = df[column].abs() if column == "voltage_deviation_percent" else df[column]
    risk_score += values.rank(method="first", pct=True) * weight

# Assign relative demonstration priorities
rank = risk_score.rank(method="first", pct=True)

df["simulated_maintenance_priority"] = "Low"
df.loc[rank > 0.70, "simulated_maintenance_priority"] = "Medium"
df.loc[rank > 0.90, "simulated_maintenance_priority"] = "High"

# Save as a new file; preserve the original dataset
output_file = folder / "transformer_guard_synthetic_dataset_v2.csv"
df.to_csv(output_file, index=False)

print("New demonstration dataset created!")
print("\nPriority counts:")
print(df["simulated_maintenance_priority"].value_counts())

print("\nSaved to:", output_file.name)