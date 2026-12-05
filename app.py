
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import joblib

st.set_page_config(
    page_title="Transformer Guard",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Transformer Guard")
st.subheader("AI-Based Predictive Maintenance of Distribution Transformers")

st.info(
    "Development mode: This dashboard currently uses synthetic "
    "demonstration data, not real utility records."
)

# Load dataset automatically
file_path = Path(__file__).parent / "transformer_guard_synthetic_dataset_v2.csv"

if not file_path.exists():
    st.error("Dataset not found. Keep the CSV file in the same folder as app.py.")
    st.stop()

df = pd.read_csv(file_path)
# Load trained machine learning model
model_data = joblib.load(
    Path(__file__).parent / "transformer_guard_model.pkl"
)

model = model_data["model"]
features = model_data["features"]

# Overview
st.header("Transformer Monitoring Overview")

total_transformers = df["transformer_id"].nunique()
average_load = df["load_percent"].mean()
average_temperature = df["oil_temperature_c"].mean()

col1, col2, col3 = st.columns(3)

col1.metric("Total Transformers", total_transformers)
col2.metric("Average Loading", f"{average_load:.1f}%")
col3.metric("Average Oil Temperature", f"{average_temperature:.1f} °C")

st.divider()

# Maintenance priority
st.header("Simulated Maintenance Priority")

priority_counts = (
    df.groupby("simulated_maintenance_priority")["transformer_id"]
    .count()
    .reindex(["High", "Medium", "Low"], fill_value=0)
)

fig = px.bar(
    x=priority_counts.index,
    y=priority_counts.values,
    labels={"x": "Priority", "y": "Number of Records"},
    title="Distribution of Simulated Maintenance Priority"
)

st.plotly_chart(fig, use_container_width=True)
st.write("Priority Counts")
st.write(priority_counts)
st.subheader("Simulated Failure Record Counts")
st.subheader("Failure vs Maintenance Priority")
st.write(pd.crosstab(
    df["simulated_maintenance_priority"],
    df["simulated_failure_within_next_90d"]
))
st.write(df["simulated_failure_within_next_90d"].value_counts())

st.divider()

# Loading analysis
st.header("Transformer Loading Analysis")

loading_fig = px.histogram(
    df,
    x="load_percent",
    nbins=20,
    title="Distribution of Transformer Loading",
    labels={"load_percent": "Loading (%)"}
)

st.plotly_chart(loading_fig, use_container_width=True)

st.divider()

# Dataset
st.header("Transformer Data Records")

st.dataframe(df, use_container_width=True)

st.caption(
    "All failure labels and maintenance priorities are simulated. "
    "They are not validated real-world predictions or maintenance instructions."
)
st.divider()

st.header("AI-Based Transformer Analysis")

st.info(
    "Experimental model demonstration using synthetic data. "
    "This is not a validated real-world failure prediction."
)

# Get the latest record for each transformer
latest_records = (
    df.sort_values("month_index")
    .groupby("transformer_id")
    .tail(1)
    .sort_values("transformer_id")
)

# Select transformer
selected_id = st.selectbox(
    "Select Transformer",
    latest_records["transformer_id"].tolist()
)

# Get selected transformer data
selected_data = latest_records[
    latest_records["transformer_id"] == selected_id
]

X_selected = selected_data[features]

# Generate model prediction
prediction = model.predict(X_selected)[0]
probability = model.predict_proba(X_selected)[0]

failure_probability = probability[
    list(model.classes_).index(1)
] * 100

st.subheader(f"Analysis Result: {selected_id}")

col1, col2 = st.columns(2)

col1.metric(
    "Model-estimated simulated failure score",
    f"{failure_probability:.1f}%"
)

col2.metric(
    "Predicted class",
    str(prediction)
)

if prediction == 1:
    st.warning("The model classified this record as Class 1.")
else:
    st.success("The model classified this record as Class 0.")

st.subheader("Selected Transformer Parameters")
st.subheader("Selected Transformer Risk Indicators")

risk_indicators = {
    "Loading": selected_data["load_percent"].iloc[0],
    "Oil Temperature": selected_data["oil_temperature_c"].iloc[0],
    "Voltage Deviation": abs(selected_data["voltage_deviation_percent"].iloc[0]),
    "Overload Hours": selected_data["overload_hours_last_30d"].iloc[0]
}

risk_df = pd.DataFrame(
    list(risk_indicators.items()),
    columns=["Parameter", "Recorded Value"]
)

st.dataframe(risk_df, use_container_width=True)

st.caption(
    "These are the selected transformer's recorded synthetic readings. "
    "They are not individual explanations of the ML prediction."
)
st.subheader("Selected Transformer Operating Conditions")

col1, col2, col3 = st.columns(3)

col1.metric("Loading", f"{selected_data['load_percent'].iloc[0]:.1f}%")
col2.metric("Oil Temperature", f"{selected_data['oil_temperature_c'].iloc[0]:.1f} °C")
col3.metric("Ambient Temperature", f"{selected_data['ambient_temperature_c'].iloc[0]:.1f} °C")

col4, col5, col6 = st.columns(3)

col4.metric("Voltage Deviation", f"{selected_data['voltage_deviation_percent'].iloc[0]:.1f}%")
col5.metric("Overload Hours", f"{selected_data['overload_hours_last_30d'].iloc[0]:.1f}")
col6.metric("Maintenance Count", f"{selected_data['maintenance_count_last_12m'].iloc[0]}")

st.caption(
    "Class 0 and Class 1 refer to synthetic training labels. "
    "The score is not a real-world probability of transformer failure."
)
st.divider()

st.subheader("What Influences the Model Prediction?")

importance_df = pd.DataFrame({
    "Parameter": features,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=True
)

fig = px.bar(
    importance_df,
    x="Importance",
    y="Parameter",
    orientation="h",
    title="Model Feature Importance"
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Feature importance shows how much the model relied on each input "
    "when making predictions. It does not prove cause and effect."
)
st.divider()

st.header("Transformer Comparison")

transformer_ids = latest_records["transformer_id"].tolist()

compare_col1, compare_col2 = st.columns(2)

with compare_col1:
    transformer_1 = st.selectbox(
        "Select First Transformer",
        transformer_ids,
        index=0,
        key="compare_transformer_1"
    )

with compare_col2:
    second_options = [
        t for t in transformer_ids if t != transformer_1
    ]

    transformer_2 = st.selectbox(
        "Select Second Transformer",
        second_options,
        index=0,
        key="compare_transformer_2"
    )

data_1 = latest_records[
    latest_records["transformer_id"] == transformer_1
]

data_2 = latest_records[
    latest_records["transformer_id"] == transformer_2
]

score_1 = model.predict_proba(data_1[features])[0][
    list(model.classes_).index(1)
] * 100

score_2 = model.predict_proba(data_2[features])[0][
    list(model.classes_).index(1)
] * 100

st.subheader("Operating Condition Comparison")

comparison_df = pd.DataFrame({
    "Parameter": [
        "Loading (%)",
        "Oil Temperature (°C)",
        "Voltage Deviation (%)",
        "Overload Hours",
        "Maintenance Count"
    ],
    transformer_1: [
        data_1["load_percent"].iloc[0],
        data_1["oil_temperature_c"].iloc[0],
        data_1["voltage_deviation_percent"].iloc[0],
        data_1["overload_hours_last_30d"].iloc[0],
        data_1["maintenance_count_last_12m"].iloc[0]
    ],
    transformer_2: [
        data_2["load_percent"].iloc[0],
        data_2["oil_temperature_c"].iloc[0],
        data_2["voltage_deviation_percent"].iloc[0],
        data_2["overload_hours_last_30d"].iloc[0],
        data_2["maintenance_count_last_12m"].iloc[0]
    ]
})

st.dataframe(comparison_df, use_container_width=True)

st.subheader("Model Score Comparison")

score_col1, score_col2 = st.columns(2)

score_col1.metric(
    f"{transformer_1} - Class 1 Score",
    f"{score_1:.1f}%"
)

score_col2.metric(
    f"{transformer_2} - Class 1 Score",
    f"{score_2:.1f}%"
)

st.caption(
    "Comparison uses the latest synthetic record for each transformer. "
    "Class 1 scores are model outputs based on synthetic training labels, "
    "not real-world failure probabilities."
)
