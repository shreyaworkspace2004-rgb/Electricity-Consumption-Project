import joblib
import numpy as np
import os

# Load model
MODEL_PATH = os.path.join("models", "model.pkl")

if not os.path.exists(MODEL_PATH):
    print("Model file not found!")
    exit()

model = joblib.load(MODEL_PATH)

print("\n⚡ Electricity Consumption Prediction")
print("-" * 40)

# User Input
hour = int(input("Enter Hour (0-23): "))
temperature = float(input("Enter Temperature (°C): "))
humidity = float(input("Enter Humidity (%): "))
day = int(input("Enter Day (1-31): "))
month = int(input("Enter Month (1-12): "))
day_of_week = int(input("Enter Day Of Week (0=Mon, 6=Sun): "))
holiday = int(input("Holiday? (0=No, 1=Yes): "))

# Create feature array
features = np.array([[
    hour,
    temperature,
    humidity,
    day,
    month,
    day_of_week,
    holiday
]])

# Prediction
prediction = model.predict(features)

print("\n🔮 Predicted Electricity Consumption")
print(f"⚡ {prediction[0]:.2f} kWh")