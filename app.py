import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="House Price Prediction", page_icon="🏠")

st.title("🏠 House Price Prediction")
st.write("Enter house details to predict the price.")

MODEL_PATH = Path("house_price_model.pkl")

if not MODEL_PATH.exists():
    st.warning("Model file 'house_price_model.pkl' not found. Train your model first and place it in this folder.")
    st.stop()

model = joblib.load(MODEL_PATH)

area = st.number_input("Area (Square Feet)", min_value=100, value=1000, step=50)
bedrooms = st.number_input("Bedrooms", min_value=1, value=2, step=1)
bathrooms = st.number_input("Bathrooms", min_value=1, value=2, step=1)

if st.button("Predict House Price"):
    input_data = pd.DataFrame({
        "area": [area],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms]
    })

    prediction = model.predict(input_data)[0]
    st.success(f"Predicted House Price: ₹ {prediction:,.2f}")
