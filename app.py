import joblib
import pandas as pd
import streamlit as st

saved = joblib.load("churn_model.pkl")
model, columns, threshold = saved["model"], saved["columns"], saved["threshold"]

st.title("Customer Churn Prediction")

yn = ["No", "Yes"]
net = ["No", "Yes", "No internet service"]
row = {
    "gender": st.selectbox("Gender", ["Female", "Male"]),
    "SeniorCitizen": int(st.selectbox("Senior citizen", yn) == "Yes"),
    "Partner": st.selectbox("Partner", yn),
    "Dependents": st.selectbox("Dependents", yn),
    "tenure": st.number_input("Tenure (months)", 0, 72, 12),
    "PhoneService": st.selectbox("Phone service", ["Yes", "No"]),
    "MultipleLines": st.selectbox("Multiple lines", ["No", "Yes", "No phone service"]),
    "InternetService": st.selectbox("Internet service", ["DSL", "Fiber optic", "No"]),
}
for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]:
    row[col] = st.selectbox(col, net)
row["Contract"] = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
row["PaperlessBilling"] = st.selectbox("Paperless billing", yn)
row["PaymentMethod"] = st.selectbox("Payment method", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)"])
row["MonthlyCharges"] = st.number_input("Monthly charges", 0.0, 200.0, 70.0)
row["TotalCharges"] = st.number_input("Total charges", 0.0, 10000.0, 840.0)

if st.button("Predict"):
    X = pd.get_dummies(pd.DataFrame([row]), dtype=int)
    X = X.reindex(columns=columns, fill_value=0)
    p = model.predict_proba(X)[0, 1]
    st.metric("Churn risk", f"{p:.0%}")
    if p >= threshold:
        st.error("Likely to leave")
    else:
        st.success("Likely to stay")
