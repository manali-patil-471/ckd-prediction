import streamlit as st
import numpy as np
import pandas as pd
import joblib
from keras.models import load_model

# Load model and scaler
model = load_model("Project/ann_mmodel.keras")  # Make sure name matches the actual file
scaler = joblib.load("Project/scaler.pkl")

# Input fields
st.title("Chronic Kidney Disease Prediction")

# Create inputs for 24 features
feature_names = [
    "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu",
    "sc", "sod", "pot", "hemo", "pcv", "wc", "rc", "htn", "dm", "cad",
    "appet", "pe", "ane"
]

input_data = {}
for feature in feature_names:
    input_data[feature] = st.text_input(f"Enter {feature}:")

# Predict button
if st.button("Predict"):
    try:
        # Convert input to DataFrame
        input_df = pd.DataFrame([input_data])

        # Convert appropriate fields to numeric
        input_df = input_df.apply(pd.to_numeric, errors='ignore')

        # Scale input
        input_scaled = scaler.transform(input_df)

        # Predict
        prediction = model.predict(input_scaled)
        result = "CKD Detected" if prediction[0][0] >= 0.5 else "No CKD"

        st.success(f"Prediction: {result}")
    except Exception as e:
        st.error(f"Error: {str(e)}")
