import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Dataset
df = pd.read_csv("data/electricity_consumption_dataset.csv")

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)

# Features and Target
X = df[['Hour',
        'Temperature',
        'Humidity',
        'Day',
        'Month',
        'DayOfWeek',
        'Holiday']]

y = df['Load_kWh']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Train Model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Training Completed!")

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("-" * 30)
print("MAE :", round(mae, 2))
print("MSE :", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Create models folder if not exists
os.makedirs("models", exist_ok=True)

# Save Model
joblib.dump(model, "models/model.pkl")

print("\nModel saved successfully!")
print("Location: models/model.pkl")