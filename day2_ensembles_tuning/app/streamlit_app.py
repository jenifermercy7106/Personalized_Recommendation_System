"""
Day 2 Deliverable: Streamlit app for interactive purchase-prediction using
the tuned ensemble model.
Run: streamlit run app/streamlit_app.py
"""
import streamlit as st
import joblib
import os
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "models", "best_ensemble_model.pkl")
LE_PATH = os.path.join(BASE, "models", "category_label_encoder.pkl")

st.set_page_config(page_title="Purchase Predictor — Day 2", layout="centered")
st.title("🎯 Purchase Prediction (Tuned Ensemble Model)")
st.caption("Day 2 deliverable — Ensembles & Hyperparameter Tuning")

if not os.path.exists(MODEL_PATH):
    st.warning("Model not found. Run `python run_day2.py` first to train and save the model.")
    st.stop()

model = joblib.load(MODEL_PATH)
le = joblib.load(LE_PATH)

st.subheader("Transaction Details")
price = st.slider("Price", 10.0, 20000.0, 1500.0)
quantity = st.slider("Quantity", 1, 10, 1)
category = st.selectbox("Category", list(le.classes_))
day_of_week = st.selectbox("Day of Week (0=Mon)", list(range(7)))
month = st.selectbox("Month", list(range(1, 13)))
is_weekend = 1 if day_of_week in (5, 6) else 0

total_value = price * quantity
category_encoded = le.transform([category])[0]

X = pd.DataFrame([{
    "price": price, "quantity": quantity, "total_value": total_value,
    "day_of_week": day_of_week, "month": month, "is_weekend": is_weekend,
    "category_encoded": category_encoded,
}])

if st.button("Predict"):
    proba = model.predict_proba(X)[0, 1]
    pred = model.predict(X)[0]
    st.metric("Purchase Probability", f"{proba:.1%}")
    if pred == 1:
        st.success("Likely to purchase ✅")
    else:
        st.warning("Likely to abandon ⚠️")
