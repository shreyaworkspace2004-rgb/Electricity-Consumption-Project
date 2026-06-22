import pandas as pd

df = pd.read_csv("data/electricity.csv")

# Convert date
df['Date'] = pd.to_datetime(df['Date'])

# Extract features
df['day'] = df['Date'].dt.day
df['month'] = df['Date'].dt.month
df['hour'] = df['Hour']

# Drop unused columns
df.drop(['Date', 'Hour'], axis=1, inplace=True)

# Handle missing values
df = df.dropna()