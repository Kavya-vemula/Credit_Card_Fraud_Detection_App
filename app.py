
import streamlit as st
import pandas as pd
import joblib

# Load trained machine learning model
model = joblib.load("Best_Fraud_Detection_Model.pkl")

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Application heading
st.title("💳 Credit Card Fraud Detection System")
st.write("Machine Learning Based Fraud Detection Using Random Forest")

st.divider()

st.subheader("Enter Transaction Details")

st.info(
    "Enter the transaction features below. "
    "V1 to V28 are anonymized features from the dataset."
)

# Input form
with st.form("fraud_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        time = st.number_input(
            "Transaction Time",
            min_value=0.0,
            value=0.0
        )

        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=100.0
        )

    features = {}

    with st.expander("Advanced Transaction Features (V1–V28)"):

       st.info("These are anonymized features from the original dataset.")

       columns = st.columns(4)

       for i in range(1, 29):
          with columns[(i - 1) % 4]:
             features[f"V{i}"] = st.number_input(
                f"V{i}",
                value=0.0,
                format="%.6f"
            )

    predict_button = st.form_submit_button(
        "🔍 Predict Transaction"
    )

# Prediction
if predict_button:

    input_data = {
        "Time": time,
        **features,
        "Amount": amount
    }

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ FRAUDULENT TRANSACTION DETECTED!")
        st.write("The model predicts this transaction as FRAUD.")

    else:
        st.success("✅ NORMAL TRANSACTION")
        st.write("The model predicts this transaction as NORMAL.")

    st.caption(
        "Prediction generated using the trained Random Forest model."
    )
