
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 1. Define input X (a two-dimensional feature matrix) and target y.
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float).reshape(-1, 1)
y = np.array([0.7, 1.1, 1.7, 2.0, 2.8, 3.0, 3.8, 4.1, 4.7, 5.0], dtype=float)

# 2. Hold out two examples before fitting the model.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Learn the relationship using only training examples.
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Predict held-out outcomes and evaluate squared errors.
predictions = model.predict(X_test)

print("Synthetic teaching data: 8 training examples, 2 test examples.")
for value, actual, predicted in zip(X_test.ravel(), y_test, predictions):
    print(f"Input: {value:g} | Actual: {actual:.2f} | Predicted: {predicted:.2f}")

print(f"Mean squared error: {mean_squared_error(y_test, predictions):.4f} (squared target units)")
print(f"Prediction for 6.5 daily light hours: {model.predict([[6.5]])[0]:.2f} weekly growth (cm)")

# 5. Save a visualization beside this Python file.
grid = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)

plt.scatter(X_train.ravel(), y_train, label="Training examples")
plt.scatter(X_test.ravel(), y_test, label="Test examples", marker="s")
plt.scatter(X_test.ravel(), predictions, label="Test predictions", marker="x", s=80)
plt.plot(grid.ravel(), model.predict(grid), label="Learned line", color="gray")

plt.xlabel("daily light hours")
plt.ylabel("weekly growth (cm)")
plt.title("Plant Growth 1 (synthetic data)")
plt.legend()
plt.tight_layout()

output_path = Path(__file__).with_name("plant_growth.png")
plt.savefig(output_path, dpi=150)
plt.show()
