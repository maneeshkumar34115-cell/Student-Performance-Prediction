
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Load saved model
BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "models" / "student_model.pkl")
trf = joblib.load(BASE_DIR / "models" / "transformer.pkl")

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓"
)

st.title("🎓 Student Performance Prediction")
st.write("Predict a student's Mathematics Score")

st.divider()

st.subheader("Enter Student Details")

gender = st.selectbox("Gender", ["male", "female"])

race = st.selectbox(
    "Race/Ethnicity",
    ["group A", "group B", "group C", "group D", "group E"]
)

education = st.selectbox(
    "Parental Level of Education",
    [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree"
    ]
)

lunch = st.selectbox("Lunch", ["standard", "free/reduced"])

preparation = st.selectbox(
    "Test Preparation Course", ["none", "completed"]
)

reading = st.number_input(
    "Reading Score", 0, 100, 75
)

writing = st.number_input(
    "Writing Score", 0, 100, 80
)

if st.button("Predict Math Score"):

    new_student = pd.DataFrame({
        "gender": [gender],
        "race/ethnicity": [race],
        "parental level of education": [education],
        "lunch": [lunch],
        "test preparation course": [preparation],
        "reading score": [reading],
        "writing score": [writing]
    })

    transformed = trf.transform(new_student)

    prediction = model.predict(transformed)

    predicted_score = np.expm1(prediction[0])

    predicted_score = np.clip(predicted_score, 0, 100)

    st.success("Prediction completed!")

    st.metric(
        "Predicted Mathematics Score",
        f"{predicted_score:.2f} / 100"
    )
