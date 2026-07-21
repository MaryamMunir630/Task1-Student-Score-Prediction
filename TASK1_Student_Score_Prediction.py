import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

data = pd.read_csv("StudentPerformanceFactors.csv")
print(data.head())
print(data.info())
print(data.describe())

print(data.isnull().sum())
print("Duplicate Rows:", data.duplicated().sum())

data.fillna({
    "Teacher_Quality": data["Teacher_Quality"].mode()[0],
    "Parental_Education_Level": data["Parental_Education_Level"].mode()[0],
    "Distance_from_Home": data["Distance_from_Home"].mode()[0]
}, inplace=True)

plt.figure(figsize=(7,5))
plt.hist(data["Exam_Score"], bins=10, edgecolor="black")

plt.title("Distribution of Exam Scores")
plt.xlabel("Exam Score")
plt.ylabel("Number of Students")

plt.show()

plt.figure(figsize=(7,5))

plt.scatter(data["Hours_Studied"], data["Exam_Score"])

plt.title("Hours Studied vs Exam Score")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")

plt.show()

X = data[["Hours_Studied"]]
y = data["Exam_Score"]
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

plt.figure(figsize=(7,5))

plt.scatter(X_test, y_test, label="Actual Scores")

plt.plot(X_test, y_pred, color="red", label="Regression Line")

plt.title("Linear Regression Prediction")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")

plt.legend()

plt.show()

print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

