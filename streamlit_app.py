import json
import requests
import streamlit as st

st.set_page_config(
    page_title="Genetic Disorder Screening",
    page_icon="🧬",
    layout="centered"
)

st.title("Genetic Disorder Subclass Screening")
st.caption("SVM-based screening demo — not a medical diagnosis.")

# Load saved input field information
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
                patient_data[field] = st.selectbox(field, choices)
            else:
                patient_data[field] = st.text_input(field)

    submitted = st.form_submit_button("Predict Disorder Subclass")

if submitted:
    try:
        response = requests.post(
            "http://127.0.0.1:5000/predict",
            json=patient_data,
            timeout=60
        )

        if response.status_code == 200:
            result = response.json()

            st.success(
                "Predicted Disorder Subclass: "
                + result["predicted_disorder_subclass"]
            )
            st.write("Model:", result["model"])
            st.write("Kernel:", result["kernel"])
            st.warning(result["note"])
        else:
            st.error(response.json().get("error", "Prediction failed."))

    except requests.exceptions.RequestException:
        st.error("Flask API is not running. Please start the API and try again.")
