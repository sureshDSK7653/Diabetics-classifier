import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("models/diabetics_model.pkl")

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺"
)

st.title("🩺 Diabetes Prediction")
st.write("Enter diabetes details to predict the outcome.")

# User Inputs
pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=3)
glucose = st.number_input("Glucose", min_value=0, max_value=200, value=120)
blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=150, value=70)
skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
insulin = st.number_input("Insulin", min_value=0, max_value=850, value=100)
bmi = st.number_input("BMI", min_value=0, max_value=67, value=25)
diabetes_pedigree_function = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.5)
absences = st.number_input("Absences", min_value=0, max_value=100, value=5)

if st.button("Predict Outcome"):
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree_function, absences]])

    prediction = model.predict(input_data)

    st.success(f"Predicted Outcome: {prediction[0]}")