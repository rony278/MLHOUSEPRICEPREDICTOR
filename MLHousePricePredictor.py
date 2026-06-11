import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import matplotlib.pyplot as plt

print("="*50)
print("ML HOUSE PRICE PREDICTOR")
print("="*50)

# Load Data
df = pd.read_csv("housing_data.csv")

# Features and Target
X = df[["Area","Bedrooms","Bathrooms"]]
y = df["Price"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor(n_estimators=100)
}

results = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    r2 = r2_score(y_test, predictions)

    results[name] = [rmse, r2]

    print("\n",name)
    print("RMSE:", round(rmse,2))
    print("R2 Score:", round(r2,4))

# Best Model
best_model = min(results, key=lambda x: results[x][0])

print("\nBest Model:", best_model)

# Model Comparison Chart
model_names = list(results.keys())
rmse_values = [results[m][0] for m in model_names]

plt.figure(figsize=(8,5))
plt.bar(model_names, rmse_values)

plt.title("Model Comparison (RMSE)")
plt.xlabel("Models")
plt.ylabel("RMSE")

plt.tight_layout()
plt.savefig("model_comparison.png")

# Actual vs Predicted
rf = RandomForestRegressor(n_estimators=100)
rf.fit(X_train, y_train)

pred = rf.predict(X_test)

plt.figure(figsize=(6,6))
plt.scatter(y_test, pred)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted")

plt.tight_layout()
plt.savefig("actual_vs_predicted.png")

print("\nGraphs saved successfully.")