import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv("StudentPerformanceFactors.csv")
# Select multiple features
X1 = data[[
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity"
]]

# Target variable
y1 = data["Exam_Score"]

# Convert to Polynomial Features (Degree = 2)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X1)

# Split dataset
X1_train, X1_test, y1_train, y1_test = train_test_split(
    X_poly,
    y1,
    test_size=0.2,
    random_state=42
)

# Train Polynomial Regression Model
model = LinearRegression()
model.fit(X1_train, y1_train)

# Predictions
y1_pred = model.predict(X1_test)

# Evaluation
print("Polynomial Regression with Multiple Features")
print("MAE:", mean_absolute_error(y1_test, y1_pred))
print("MSE:", mean_squared_error(y1_test, y1_pred))
print("R2 Score:", r2_score(y1_test, y1_pred))

plt.figure(figsize=(7,5))

plt.scatter(y1_test, y1_pred, alpha=0.7)

plt.plot(
    [y1_test.min(), y1_test.max()],
    [y1_test.min(), y1_test.max()],
    color="red",
    linewidth=2
)

plt.title("Polynomial Regression: Actual vs Predicted")
plt.xlabel("Actual Exam Score")
plt.ylabel("Predicted Exam Score")

plt.show()