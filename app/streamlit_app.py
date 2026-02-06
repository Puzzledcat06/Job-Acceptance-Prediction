import streamlit as st
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

# -------------------------
# App config
# -------------------------
st.set_page_config(page_title="Job Acceptance Prediction Dashboard", layout="wide")

# -------------------------
# Robust paths (relative to this file)
# -------------------------
BASE_DIR = Path(__file__).resolve().parent.parent  # project root

MODEL_PATH = BASE_DIR / "models" / "job_acceptance_rf_pipeline.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "job_acceptance_threshold.pkl"
DATA_PATH = BASE_DIR / "data" / "processed" / "hr_job_placement_engineered.csv"

# -------------------------
# Load artifacts
# -------------------------
if not MODEL_PATH.exists():
    st.error(f"Model file not found at: {MODEL_PATH}")
    st.stop()

rf_pipeline = joblib.load(MODEL_PATH)

try:
    threshold = joblib.load(THRESHOLD_PATH)
except Exception:
    threshold = 0.5  # fallback

if not DATA_PATH.exists():
    st.error(f"Data file not found at: {DATA_PATH}")
    st.stop()

df = pd.read_csv(DATA_PATH)

# Training schema (expected input columns)
train_cols = rf_pipeline.named_steps['preprocessor'].feature_names_in_

# -------------------------
# Header & KPIs
# -------------------------
st.title("📊 Job Acceptance Prediction Dashboard")

total_candidates = len(df)
placement_rate = (df['status'] == 'Placed').mean() * 100
avg_interview = df['technical_score'].mean()
avg_skills = df['skills_match_percentage'].mean()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Candidates", f"{total_candidates:,}")
col2.metric("Placement Rate (%)", f"{placement_rate:.1f}%")
col3.metric("Avg Technical Score", f"{avg_interview:.1f}")
col4.metric("Avg Skills Match (%)", f"{avg_skills:.1f}")

# High-risk KPI (model-based)
X_all = df.drop(columns=['status'])
proba_all = rf_pipeline.predict_proba(X_all)[:, 1]
high_risk_pct = (proba_all < 0.3).mean() * 100
st.metric("High-Risk Candidate (%)", f"{high_risk_pct:.1f}%")

st.divider()

# -------------------------
# Prediction Form
# -------------------------
st.subheader("🔮 Predict Job Acceptance for a Candidate")

with st.form("predict_form"):
    age_years = st.number_input("Age", 18, 60, 25)
    technical_score = st.slider("Technical Score", 0, 100, 70)
    skills_match_percentage = st.slider("Skills Match %", 0, 100, 75)
    communication_score = st.slider("Communication Score", 0, 100, 70)
    expected_ctc_lpa = st.number_input("Expected CTC (LPA)", 1.0, 50.0, 8.0)
    previous_ctc_lpa = st.number_input("Previous CTC (LPA)", 0.0, 40.0, 5.0)
    competition_level = st.selectbox("Competition Level", ["Low", "Medium", "High"])
    bond_requirement = st.selectbox("Bond Requirement", ["Required", "Not Required"])
    company_tier = st.selectbox("Company Tier", ["Tier 1", "Tier 2", "Tier 3"])

    submit = st.form_submit_button("Predict")

# -------------------------
# Inference
# -------------------------
if submit:
    # Build minimal input
    input_df = pd.DataFrame([{
        "age_years": age_years,
        "technical_score": technical_score,
        "skills_match_percentage": skills_match_percentage,
        "communication_score": communication_score,
        "expected_ctc_lpa": expected_ctc_lpa,
        "previous_ctc_lpa": previous_ctc_lpa,
        "competition_level": competition_level,
        "bond_requirement": bond_requirement,
        "company_tier": company_tier,
    }])

    # Fill missing columns expected by the pipeline
    for col in train_cols:
        if col not in input_df.columns:
            if col in df.columns and df[col].dtype != 'object':
                input_df[col] = df[col].median()
            else:
                input_df[col] = df[col].mode()[0]

    # Reorder to match training schema
    input_df = input_df[train_cols]

    # Predict
    try:
        proba = rf_pipeline.predict_proba(input_df)[0, 1]
        pred = "Placed" if proba >= threshold else "Not Placed"

        st.success(f"Acceptance Probability: {proba:.2%}")
        st.info(f"Predicted Outcome: {pred}")

        # Risk label
        if proba < 0.3:
            st.warning("Risk Level: High (Likely to Reject)")
        elif proba < 0.6:
            st.info("Risk Level: Medium")
        else:
            st.success("Risk Level: Low (Likely to Accept)")

    except Exception as e:
        st.error("Prediction failed due to input schema mismatch.")
        st.exception(e)

# -------------------------
# Footer
# -------------------------
st.caption("This tool provides decision support for HR teams. Predictions should be reviewed with human judgment.")
