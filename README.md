Job Acceptance Prediction System

An end-to-end Machine Learning application that predicts whether a candidate is likely to accept a job offer based on academic background, skills match, experience, interview performance, and job market conditions. The project includes data cleaning, feature engineering, model training with hyperparameter tuning, explainability via feature importance, and a Streamlit dashboard for real-time decision support.

Add your deployed app URL here

🧠 Problem Statement

Recruitment teams process large volumes of candidate data, but not all candidates who receive offers accept them. This system helps:

Predict job offer acceptance probability

Identify key drivers influencing acceptance

Reduce offer dropouts and hiring cycle time

Support data-driven recruitment strategies

🏗️ Project Structure
job-acceptance-prediction/
├── app/
│   └── streamlit_app.py          # Streamlit dashboard
├── data/
│   └── processed/               # Cleaned & engineered datasets
├── models/                      # (Ignored in Git) model artifacts loaded at runtime
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_modeling.ipynb
│   ├── 06_hyperparameter_tuning.ipynb
│   └── 07_explainability.ipynb
├── requirements.txt
├── .gitignore
└── README.md

🔍 Key Features

Data Cleaning & Preprocessing

Missing value handling (median/mode)

Categorical encoding (One-Hot)

Feature scaling

Inconsistency corrections

Exploratory Data Analysis (EDA)

Acceptance rate by company tier

Skills match vs placement

Interview performance vs acceptance

Competition level impact

Feature Engineering

Experience bands (Fresher/Junior/Senior)

Skills match bands (Low/Medium/High)

CTC gap features

Risk indicators

Modeling

Logistic Regression (baseline, interpretable)

Random Forest (non-linear, higher performance)

Hyperparameter tuning (GridSearchCV)

Threshold tuning for business trade-offs

Evaluation

ROC-AUC, Precision, Recall, F1-score

Confusion Matrix

Class imbalance handling

Deployment

Streamlit dashboard with KPIs and real-time prediction

Model artifacts downloaded at runtime for cloud deployment

📊 KPIs in Dashboard

Total Candidates

Placement Rate (%)

Job Acceptance Rate (%)

Average Technical Score

Average Skills Match (%)

High-Risk Candidate Percentage

⚙️ How to Run Locally
1️⃣ Create and Activate Virtual Environment
python -m venv .venv
.venv\Scripts\activate   # Windows

2️⃣ Install Dependencies
pip install -r requirements.txt

3️⃣ Run Streamlit App
streamlit run app/streamlit_app.py

🧪 Example Test Scenarios

High Acceptance Case:
High skills match, strong technical score, low competition, no bond → High probability

Low Acceptance Case:
Low skills match, high CTC gap, high competition, bond required → Low probability

🧩 Tech Stack

Python

Pandas, NumPy

Scikit-learn

Joblib

Streamlit

⚠️ Disclaimer

This application is a decision-support tool and should not be used as the sole basis for hiring decisions. Human judgment and fairness considerations are essential.
