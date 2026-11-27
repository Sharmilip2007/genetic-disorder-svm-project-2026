import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Genetic Disorder Screening",
    page_icon="🧬",
    layout="centered"
)

st.title("Genetic Disorder Subclass Screening")
st.caption("SVM-based screening demo — not a medical diagnosis.")

# Load the saved model and input information
model = joblib.load("genetic_disorder_svm.pkl")

with open("input_metadata.json", "r") as f:
    input_metadata = json.load(f)

st.subheader("Patient Information")

patient_data = {}

with st.form("patient_form"):
    for field, details in input_metadata.items():

        if details["type"] == "numeric":
            patient_data[field] = st.number_input(
                field,
                value=float(details["default"])
            )

        else:
            choices = details["choices"]

            if choices:
                patient_data[field] = st.selectbox(
                    field,
                    choices
                )
            else:
                patient_data[field] = st.text_input(field)

    submitted = st.form_submit_button(
        "Predict Disorder Subclass"
    )

if submitted:
    try:
        # Convert patient details into a DataFrame
        patient_df = pd.DataFrame([patient_data])

        # Predict using the saved SVM model
        prediction = model.predict(patient_df)[0]

        st.success(
            f"Predicted Disorder Subclass: {prediction}"
        )

        st.warning(
            "This is an educational screening demo, "
            "not a medical diagnosis. Please consult a "
            "qualified healthcare professional."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
