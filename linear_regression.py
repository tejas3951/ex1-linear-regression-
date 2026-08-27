"""
Experiment: Linear Regression - Predicting Salary from Years of Experience
Dataset: salary_data.csv (30 records, synthetically generated with realistic noise)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. Load the dataset
df = pd.read_csv("salary_data.csv")
print("First 5 rows of the dataset:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nDataset summary statistics:")
print(df.describe())

# 2. Visualize the raw data
plt.figure(figsize=(7, 5))
plt.scatter(df["YearsExperience"], df["Salary"], color="steelblue")
plt.title("Years of Experience vs Salary (Raw Data)")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("output_raw_data.png", dpi=150)
plt.close()

# 3. Prepare data for the model
X = df[["YearsExperience"]]   # feature (must be 2D)
y = df["Salary"]              # target

# 4. Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

print(f"\nModel Coefficient (slope): {model.coef_[0]:.2f}")
print(f"Model Intercept: {model.intercept_:.2f}")
print(f"Equation: Salary = {model.coef_[0]:.2f} * YearsExperience + {model.intercept_:.2f}")

# 6. Make predictions on the test set
y_pred = model.predict(X_test)

# 7. Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R2 Score): {r2:.4f}")

# 8. Plot predictions vs actual, and the regression line over full data
plt.figure(figsize=(7, 5))
plt.scatter(X_train, y_train, color="steelblue", label="Training data")
plt.scatter(X_test, y_test, color="orange", label="Testing data")
line_x = np.linspace(X["YearsExperience"].min(), X["YearsExperience"].max(), 100).reshape(-1, 1)
line_y = model.predict(pd.DataFrame(line_x, columns=["YearsExperience"]))
plt.plot(line_x, line_y, color="red", linewidth=2, label="Regression line")
plt.title("Linear Regression: Years of Experience vs Salary")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("output_regression_fit.png", dpi=150)
plt.close()

# 9. Actual vs Predicted comparison table (for the test set)
comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": np.round(y_pred, 2)
})
print("\nActual vs Predicted (Test Set):")
print(comparison)
