import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="House Price Prediction", page_icon="🏠")

st.title("🏠 House Price Prediction")

# User Inputs
area = st.number_input("Area (sq ft)", min_value=0.0)
bedrooms = st.number_input("Bedrooms", min_value=0, step=1)
bathrooms = st.number_input("Bathrooms", min_value=0.0)

# Predict button
if st.button("Predict Price"):

    # Input data तयार करणे
    input_data = pd.DataFrame({
        "area": [area],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms]
    })

    # Model load करणे
    model = joblib.load("house_price_model.pkl")

    # Prediction
    prediction = model.predict(input_data)

    st.success(f"Predicted House Price: ₹{prediction[0]:,.2f}")