import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Change file name if needed
df = pd.read_csv("House_Price.csv")

# This template expects: area, bedrooms, bathrooms, price
X = df[["area", "bedrooms", "bathrooms"]]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, "house_price_model.pkl")
print("Model saved successfully as house_price_model.pkl")
