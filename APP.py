import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("xgboost_credit_risk_model.pkl")

# Load encoders
encoders = {
    col: joblib.load(f"{col}_encoder.pkl")
    for col in [
        "Sex",
        "Housing",
        "Saving accounts",
        "Checking account"
    ]
}

st.set_page_config(
    page_title="Financial Customer Risk Intelligence",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Financial Customer Risk & Decision Intelligence")

st.write(
    "Enter customer information to estimate credit risk."
)

st.subheader("Customer Information")

age = st.number_input(
    "Age",
    min_value=18,
    max_value=80,
    value=30
)

sex = st.selectbox(
    "Sex",
    ["male", "female"]
)

job = st.number_input(
    "Job (0-3)",
    min_value=0,
    max_value=3,
    value=1
)

housing = st.selectbox(
    "Housing",
    ["own", "rent", "free"]
)

saving_accounts = st.selectbox(
    "Saving Accounts",
    ["little", "moderate", "rich", "quite rich"]
)

checking_account = st.selectbox(
    "Checking Account",
    ["little", "moderate", "rich"]
)

credit_amount = st.number_input(
    "Credit Amount",
    min_value=0,
    value=1000
)

duration = st.number_input(
    "Duration (months)",
    min_value=1,
    value=12
)

input_df = pd.DataFrame({
    "Age": [age],
    "Sex": [encoders["Sex"].transform([sex])[0]],
    "Job": [job],
    "Housing": [encoders["Housing"].transform([housing])[0]],
    "Saving accounts": [
        encoders["Saving accounts"].transform(
            [saving_accounts]
        )[0]
    ],
    "Checking account": [
        encoders["Checking account"].transform(
            [checking_account]
        )[0]
    ],
    "Credit amount": [credit_amount],
    "Duration": [duration]
})

if st.button("Predict Credit Risk"):

    # Make prediction
    prediction = model.predict(input_df)[0]

    # Get probability of GOOD class
    good_probability = model.predict_proba(input_df)[0][1]

    # Since:
    # 0 = BAD
    # 1 = GOOD
    bad_probability = 1 - good_probability

    # Risk segmentation
    if bad_probability < 0.30:
        risk_segment = "Low Risk"
    elif bad_probability < 0.60:
        risk_segment = "Medium Risk"
    else:
        risk_segment = "High Risk"

    # Display results
    st.subheader("Prediction Results")

    st.metric(
        "Risk Probability",
        f"{bad_probability:.2%}"
    )

    st.write(
        f"**Risk Segment:** {risk_segment}"
    )

    # Display prediction
    if prediction == 1:
        st.success(
            "Predicted Credit Risk: GOOD"
        )
    else:
        st.error(
            "Predicted Credit Risk: BAD"
        )