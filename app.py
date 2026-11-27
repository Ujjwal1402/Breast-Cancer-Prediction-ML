
import streamlit as st
import pandas as pd
import joblib
import json

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🩺",
    layout="wide"
)

@st.cache_resource
def load_files():
    model = joblib.load("breast_cancer_model.pkl")
    scaler = joblib.load("breast_cancer_scaler.pkl")

    with open("feature_names.json") as f:
        feature_names = json.load(f)

    with open("feature_defaults.json") as f:
        defaults = json.load(f)

    return model, scaler, feature_names, defaults


model, scaler, feature_names, defaults = load_files()

st.title("Breast Cancer Prediction System")
st.write("Enter tumor measurements to get a model prediction.")

st.warning("Educational use only. Not a medical diagnosis.")

st.subheader("Tumor Measurements")

input_values = {}

with st.form("prediction_form"):

    for i in range(0, len(feature_names), 3):
        cols = st.columns(3)

        for col, feature in zip(cols, feature_names[i:i+3]):
            with col:
                input_values[feature] = st.number_input(
                    feature,
                    value=defaults[feature],
                    format="%.6f"
                )

    submitted = st.form_submit_button("Predict Diagnosis")

if submitted:

    input_df = pd.DataFrame(
        [[input_values[name] for name in feature_names]],
        columns=feature_names
    )

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Prediction: Malignant")
    else:
        st.success("Prediction: Benign")

    st.metric(
        "Malignant Probability",
        f"{probability * 100:.2f}%"
    )
