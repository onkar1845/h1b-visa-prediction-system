import streamlit as st
import pickle
import numpy as np
import json
import os

# -------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------

st.set_page_config(
    page_title="H1B Visa Prediction System",
    page_icon="🎓",
    layout="centered"
)

# -------------------------------------------------------
# PATHS
# -------------------------------------------------------

BASE_DIR = os.path.dirname(__file__)

MODEL_PATH = os.path.join(BASE_DIR, "models", "visa_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "models", "features.json")

# -------------------------------------------------------
# LOAD MODEL
# -------------------------------------------------------

@st.cache_resource
def load_files():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    with open(FEATURES_PATH, "r") as f:
        feature_names = json.load(f)

    return model, scaler, feature_names


try:
    model, scaler, feature_names = load_files()

except Exception as e:
    st.error(f"Unable to load model files.\n\n{e}")
    st.stop()

# -------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------

st.sidebar.title("📌 About")

st.sidebar.info(
"""
### H1B Visa Prediction System

This application predicts the probability of H1B Visa approval using a Machine Learning model.

**Model:** Random Forest

**Framework:** Streamlit

**Language:** Python

**Developer:** Onkar Koli
"""
)

# -------------------------------------------------------
# MAIN UI
# -------------------------------------------------------

st.title("🎓 H1B Visa Prediction System")

st.write(
    "Predict the likelihood of H1B Visa approval using Machine Learning."
)

st.markdown("---")

st.subheader("Enter Candidate Details")

# -------------------------------------------------------
# DROPDOWN VALUES
# -------------------------------------------------------

job_options = sorted([
    col.replace("JOB_TITLE_", "")
    for col in feature_names
    if col.startswith("JOB_TITLE_")
])

employer_state_options = sorted([
    col.replace("EMPLOYER_STATE_", "")
    for col in feature_names
    if col.startswith("EMPLOYER_STATE_")
])

worksite_state_options = sorted([
    col.replace("WORKSITE_STATE_", "")
    for col in feature_names
    if col.startswith("WORKSITE_STATE_")
])

# -------------------------------------------------------
# INPUTS
# -------------------------------------------------------

col1, col2 = st.columns(2)

with col1:
    job_title = st.selectbox(
        "Job Role",
        job_options
    )

    employer_state = st.selectbox(
        "Employer State",
        employer_state_options
    )

with col2:
    worksite_state = st.selectbox(
        "Worksite State",
        worksite_state_options
    )

    full_time = st.selectbox(
        "Full Time Position",
        ["Yes", "No"]
    )

salary = st.number_input(
    "Annual Salary (USD)",
    min_value=30000,
    max_value=250000,
    value=80000,
    step=1000
)

full_time = 1 if full_time == "Yes" else 0

# -------------------------------------------------------
# PREPARE FEATURES
# -------------------------------------------------------

input_dict = dict.fromkeys(feature_names, 0)

input_dict["PREVAILING_WAGE"] = salary
input_dict["FULL_TIME_POSITION"] = full_time

job_col = f"JOB_TITLE_{job_title}"
emp_col = f"EMPLOYER_STATE_{employer_state}"
work_col = f"WORKSITE_STATE_{worksite_state}"

if job_col in input_dict:
    input_dict[job_col] = 1

if emp_col in input_dict:
    input_dict[emp_col] = 1

if work_col in input_dict:
    input_dict[work_col] = 1

features = np.array([list(input_dict.values())])

# -------------------------------------------------------
# PREDICTION
# -------------------------------------------------------

if st.button("Predict Visa Outcome", use_container_width=True):

    with st.spinner("Analyzing application..."):

        features_scaled = scaler.transform(features)

        probability = model.predict_proba(features_scaled)[0][1]

        prediction = 1 if probability >= 0.5 else 0

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Approval Chance",
            f"{probability*100:.2f}%"
        )

    with col2:
        st.metric(
            "Rejection Chance",
            f"{(1-probability)*100:.2f}%"
        )

    st.markdown("### Prediction")

    if prediction == 1:
        st.success("✅ Visa is likely to be Approved")

    else:
        st.error("❌ Visa is likely to be Denied")

# -------------------------------------------------------
# WARNINGS
# -------------------------------------------------------

if salary < 30000:
    st.warning(
        "⚠️ Salary appears lower than the typical range for many H1B positions."
    )

# -------------------------------------------------------
# FOOTER
# -------------------------------------------------------

st.markdown("---")

st.caption("Developed by Onkar Koli | Machine Learning Project")