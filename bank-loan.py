import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Loan Approval Predictor", page_icon="💰", layout="centered")

MODEL_PATH = "model.pkl"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Could not find `{MODEL_PATH}`. Run `python train_model.py` first "
            "to generate the dataset and train the model."
        )
        st.stop()
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["feature_names"], bundle["test_accuracy"]


model, feature_names, test_accuracy = load_model()

st.title("💰 Loan Approval Predictor")
st.caption(f"Model test accuracy: {test_accuracy * 100:.1f}%")

st.divider()

col1, col2 = st.columns(2)
with col1:
    income = st.number_input("Annual Income ($)", min_value=0, value=50000, step=1000)
    credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=700)
with col2:
    loan_amount = st.number_input("Requested Loan Amount ($)", min_value=0, value=15000, step=500)
    st.metric("Loan-to-Income Ratio", f"{(loan_amount / income * 100) if income else 0:.1f}%")

st.divider()

if st.button("Predict Eligibility", type="primary", use_container_width=True):
    user_data = pd.DataFrame(
        [[income, credit_score, loan_amount]], columns=feature_names
    )
    prediction = model.predict(user_data)[0]
    probability = model.predict_proba(user_data)[0][1] * 100

    if prediction == 1:
        st.success(f"🎉 **Approved!** Estimated approval probability: {probability:.1f}%")
    else:
        st.error(f"❌ **Denied.** Estimated approval probability: {probability:.1f}%")

    st.progress(min(int(probability), 100))

    st.subheader("What drives this prediction?")
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=True)
    st.bar_chart(importance_df.set_index("Feature"))
