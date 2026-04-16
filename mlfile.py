 # Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# Task 1: Create Synthetic Dataset
# -----------------------------

np.random.seed(42)

n = 60  # at least 50 records

data = pd.DataFrame({
    'area_sqft': np.random.randint(500, 3000, n),
    'num_bedrooms': np.random.randint(1, 5, n),
    'age_years': np.random.randint(0, 30, n)
})

# Create target variable (price) with some logic + noise
data['price_lakhs'] = (
    data['area_sqft'] * 0.05 +
    data['num_bedrooms'] * 10 -
    data['age_years'] * 0.3 +
    np.random.normal(0, 5, n)
)

# Features and target
X = data[['area_sqft', 'num_bedrooms', 'age_years']]
y = data['price_lakhs']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build model
model = LinearRegression()
model.fit(X_train, y_train)

# Print intercept and coefficients
print("Intercept:", model.intercept_)
print("Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef}")

# Predictions
y_pred = model.predict(X_test)

# Display first 5 actual vs predicted
results = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})

print("\nFirst 5 Actual vs Predicted values:")
print(results.head())


# -----------------------------
# Task 2: Model Evaluation
# -----------------------------

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Metrics:")
print("MAE:", mae)
print("RMSE:", rmse)
print("R² Score:", r2)

# Explanation (IMPORTANT for marks)
# MAE tells the average absolute difference between predicted and actual prices.
# RMSE gives higher weight to large errors, showing how severe big mistakes are.
# R² indicates how well the model explains variance (closer to 1 = better fit).


# -----------------------------
# Task 3: Residual Analysis
# -----------------------------

# Residuals
residuals = y_test - y_pred

# Plot histogram
plt.figure()
plt.hist(residuals, bins=15)
plt.title("Histogram of Residuals")
plt.xlabel("Residual (Actual - Predicted)")
plt.ylabel("Frequency")
plt.show()

# Explanation (IMPORTANT for marks)
# Residual is the difference between actual and predicted value.
# If the histogram is roughly symmetric around zero, the model is good.
# Skewness or wide spread suggests bias or poor predictions.
