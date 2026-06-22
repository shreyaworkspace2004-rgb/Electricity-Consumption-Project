import streamlit as st
import joblib
import numpy as np
import os

# Page Configuration
st.set_page_config(
    page_title="Electricity Consumption Prediction",
    page_icon="⚡",
    layout="centered"
)

# Title
st.title("⚡ Electricity Consumption Prediction")
st.write("Enter the details below to predict electricity consumption.")

# Model Path
MODEL_PATH = os.path.join("models", "model.pkl")

# Check Model
if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found!\nExpected: {MODEL_PATH}")
    st.stop()

# Load Model
model = joblib.load(MODEL_PATH)

# Input Fields
temperature = st.number_input(
    "🌡 Temperature (°C)",
    min_value=-10.0,
    max_value=60.0,
    value=25.0
)

humidity = st.number_input(
    "💧 Humidity (%)",
    min_value=0.0,
    max_value=100.0,
    value=60.0
)

hour = st.slider(
    "🕒 Hour",
    min_value=0,
    max_value=23,
    value=12
)

day = st.slider(
    "📅 Day",
    min_value=1,
    max_value=31,
    value=15
)

month = st.slider(
    "📆 Month",
    min_value=1,
    max_value=12,
    value=6
)

day_of_week = st.selectbox(
    "📌 Day of Week",
    [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]
)

holiday = st.selectbox(
    "🎉 Holiday",
    [0, 1]
)

# Convert Day Name to Number
day_mapping = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6
}

day_of_week_num = day_mapping[day_of_week]

# Prediction
if st.button("Predict Consumption"):

    features = np.array([[
        hour,
        temperature,
        humidity,
        day,
        month,
        day_of_week_num,
        holiday
    ]])

    prediction = model.predict(features)

    st.success(
        f"⚡ Predicted Electricity Consumption: {prediction[0]:.2f} kWh"
    )

    st.balloons()

# Sidebar
st.sidebar.header("Project Information")
st.sidebar.write("""
**Machine Learning Project**
- Algorithm: Random Forest Regressor
- Target: Load_kWh
- Features:
  - Hour
  - Temperature
  - Humidity
  - Day
  - Month
  - DayOfWeek
  - Holiday
""")