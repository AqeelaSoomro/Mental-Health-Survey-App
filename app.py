import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("random_forest_survey_model.pkl")

st.set_page_config(page_title="Mental Health Treatment Prediction", layout="centered")

st.title("🧠 Mental Health Treatment Prediction App")
st.write("Based on the Mental Health in Tech Survey dataset")

# ---------------------------
# Helper encoding functions
# ---------------------------
def yes_no(val):
    return 1 if val == "Yes" else 0

def gender_encode(val):
    return 0 if val == "Female" else 1

# ---------------------------
# User Inputs
# ---------------------------
age = st.number_input("Age", min_value=15, max_value=80, value=30)

gender = gender_encode(
    st.selectbox("Gender", ["Female", "Male"])
)

family_history = yes_no(
    st.selectbox("Family History of Mental Illness", ["Yes", "No"])
)

work_interfere = st.selectbox(
    "Work Interference Due to Mental Health",
    ["Never", "Rarely", "Sometimes", "Often"]
)

work_interfere_map = {
    "Never": 0,
    "Rarely": 1,
    "Sometimes": 2,
    "Often": 3
}

remote_work = yes_no(
    st.selectbox("Remote Work Option", ["Yes", "No"])
)

tech_company = yes_no(
    st.selectbox("Tech Company", ["Yes", "No"])
)

benefits = st.selectbox(
    "Mental Health Benefits",
    ["Yes", "No", "Don't know"]
)

benefits_map = {
    "No": 0,
    "Yes": 1,
    "Don't know": 2
}

care_options = st.selectbox(
    "Care Options Available",
    ["Yes", "No", "Not sure"]
)

care_map = {
    "No": 0,
    "Yes": 1,
    "Not sure": 2
}

anonymity = st.selectbox(
    "Anonymity Protected",
    ["Yes", "No", "Don't know"]
)

anonymity_map = {
    "No": 0,
    "Yes": 1,
    "Don't know": 2
}

leave = st.selectbox(
    "Ease of Taking Mental Health Leave",
    ["Very difficult", "Somewhat difficult", "Somewhat easy", "Very easy", "Don't know"]
)

leave_map = {
    "Very difficult": 0,
    "Somewhat difficult": 1,
    "Somewhat easy": 2,
    "Very easy": 3,
    "Don't know": 4
}

# ---------------------------
# Prediction
# ---------------------------
if st.button("Predict Treatment Need"):
    input_data = np.array([[
        age,
        gender,
        family_history,
        work_interfere_map[work_interfere],
        remote_work,
        tech_company,
        benefits_map[benefits],
        care_map[care_options],
        anonymity_map[anonymity],
        leave_map[leave]
    ]])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("⚠️ The model predicts that mental health treatment may be needed.")
    else:
        st.success("✅ The model predicts that treatment may NOT be required.")
