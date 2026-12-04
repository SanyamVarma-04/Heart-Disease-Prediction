
import streamlit as st
import pandas as pd
import joblib


# Load trained model and preprocessing files
model = joblib.load("LogisticRegression_Heart.pkl")
scaler = joblib.load("heart_scalar.pkl")
expected_columns = joblib.load("heart_columns.pkl")


# App title
st.title("Heart Stroke Prediction By Sanyam Varma ❤️💖")
st.markdown("Provide the following details")


# User inputs
age = st.slider("Age", 1, 100, 40)

sex = st.selectbox(
    "SEX",
    ["Male", "Female"]
)

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["ATA", "NAP", "TA", "ASY"]
)

resting_bp = st.number_input(
    "Resting Blood Pressure (mm Hg)",
    min_value=80,
    max_value=200,
    value=120
)

cholesterol = st.number_input(
    "Cholesterol (mg/dL)",
    min_value=100,
    max_value=600,
    value=200
)

fasting_bs = st.selectbox(
    "Fasting Blood Sugar >120 mg/dL",
    [0, 1]
)

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

max_hr = st.slider(
    "Max Heart Rate",
    60, 220, 150
)

exercise_angina = st.selectbox(
    "Exercise Induced Angina",
    ["Yes", "No"]
)

oldpeak = st.slider(
    "Oldpeak (ST Depression)",
    0.0, 6.0, 1.0
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)


# Prediction
if st.button("Predict"):

    # Create input dictionary
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,

        "Sex_" + sex: 1,

        "ChestPainType_" + chest_pain: 1,

        "RestingECG_" + resting_ecg: 1,

        "ExerciseAngina_" + exercise_angina: 1,

        "ST_Slope_" + st_slope: 1
    }


    # Convert input into DataFrame
    input_df = pd.DataFrame([raw_input])


    # Add missing columns with 0
    for col in expected_columns:

        if col not in input_df.columns:
            input_df[col] = 0


    # Arrange columns exactly as during model training
    input_df = input_df[expected_columns]


    # Scale the input
    scaler_input = scaler.transform(input_df)


    # Make prediction
    prediction = model.predict(scaler_input)[0]


    # Display result
    if prediction == 1:

        st.error("⚠️ High Risk of Heart Stroke")

    else:
        st.success("😊 Low Risk of Heart Stroke")