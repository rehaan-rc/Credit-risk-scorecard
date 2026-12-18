import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Credit Risk Scorecard", page_icon="📊", layout="centered")

@st.cache_resource
def load_scorecard():
    with open("outputs/credit_scorecard.pkl", "rb") as f:
        return pickle.load(f)

scorecard = load_scorecard()

st.title("📊 Credit Risk Scorecard Demo")
st.caption("Logistic Regression + Monotonic WoE/IV Binning | PDO = 20, Base Odds = 50:1 @ 600 pts")

st.sidebar.header("Borrower Profile")

# Inputs matching the Give Me Some Credit features
revolving = st.sidebar.slider("Revolving Utilization (0.0 – 2.0+)", 0.0, 2.0, 0.30, 0.01)
age = st.sidebar.number_input("Age (years)", min_value=18, max_value=100, value=38)
dpd_30_59 = st.sidebar.number_input("Times 30–59 Days Past Due", min_value=0, max_value=20, value=0)
debt_ratio = st.sidebar.slider("Debt Ratio (Monthly Debt / Income)", 0.0, 3.0, 0.35, 0.05)
income_missing = st.sidebar.checkbox("Monthly Income Not Reported (Missing)")
monthly_income = np.nan if income_missing else st.sidebar.number_input("Monthly Income ($)", min_value=0, max_value=500000, value=5500, step=250)
open_credit = st.sidebar.number_input("Open Credit Lines & Loans", min_value=0, max_value=50, value=7)
dpd_90 = st.sidebar.number_input("Times 90+ Days Late", min_value=0, max_value=20, value=0)
real_estate = st.sidebar.number_input("Real Estate Loans / Lines", min_value=0, max_value=20, value=1)
dpd_60_89 = st.sidebar.number_input("Times 60–89 Days Past Due", min_value=0, max_value=20, value=0)
dependents = st.sidebar.number_input("Number of Dependents", min_value=0, max_value=15, value=1)

# Build 1-row DataFrame matching training column names
input_df = pd.DataFrame([{
    "RevolvingUtilizationOfUnsecuredLines": revolving,
    "age": age,
    "NumberOfTime30-59DaysPastDueNotWorse": dpd_30_59,
    "DebtRatio": debt_ratio,
    "MonthlyIncome": monthly_income,
    "NumberOfOpenCreditLinesAndLoans": open_credit,
    "NumberOfTimes90DaysLate": dpd_90,
    "NumberRealEstateLoansOrLines": real_estate,
    "NumberOfTime60-89DaysPastDueNotWorse": dpd_60_89,
    "NumberOfDependents": dependents
}])

if st.button("Calculate Credit Score", type="primary"):
    score = float(scorecard.score(input_df)[0])
    pd_prob = float(scorecard.predict_proba(input_df)[0, 1])

    # Update these cutoffs to match your Grade A–D min_score values from validation.py
    if score >= 582:
        grade, decision, color = "A", "APPROVE", "green"
    elif score >= 566.6:
        grade, decision, color = "B", "APPROVE", "green"
    elif score >= 554.6:
        grade, decision, color = "C", "MANUAL REVIEW", "orange"
    else:
        grade, decision, color = "D", "REJECT", "red"

    col1, col2, col3 = st.columns(3)
    col1.metric("Credit Score", f"{score:.0f}")
    col2.metric("Predicted Default Prob (PD)", f"{pd_prob:.2%}")
    col3.metric("Risk Grade", f"Grade {grade}")

    st.markdown(f"### Decision: :{color}[**{decision}**]")

    # Expected Loss snapshot (using same assumptions as validation.py)
    LGD, EAD = 0.45, 100_000
    el = pd_prob * LGD * EAD
    st.info(f"**Expected Loss Estimate (LGD=45%, EAD=₹1,00,000):** ₹{el:,.0f}")
