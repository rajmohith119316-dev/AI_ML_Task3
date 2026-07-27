# ==========================================
# AI & ML Internship - Task 3
# Linear Regression
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder

print("="*60)
print("TASK 3 - LINEAR REGRESSION")
print("="*60)

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("Housing.csv")

print("\nDataset Loaded Successfully\n")

print(df.head())

print("\nShape")
print(df.shape)

print("\nInformation")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

# -----------------------------
# Encode Categorical Columns
# -----------------------------

encoder = LabelEncoder()

for col in df.select_dtypes(include="object").columns:
    df[col] = encoder.fit_transform(df[col])

# -----------------------------
# Features and Target
# -----------------------------

X = df.drop("price", axis=1)

y = df["price"]

# -----------------------------
# Train Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples :", X_train.shape[0])
print("Testing Samples  :", X_test.shape[0])

# -----------------------------
# Linear Regression Model
# -----------------------------

model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Training Completed")

# -----------------------------
# Prediction
# -----------------------------

y_pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")

print("MAE :", mae)

print("MSE :", mse)

print("R2 Score :", r2)

# -----------------------------
# Coefficients
# -----------------------------

print("\nModel Coefficients")

coef = pd.DataFrame({
    "Feature":X.columns,
    "Coefficient":model.coef_
})

print(coef)

print("\nIntercept :", model.intercept_)

# -----------------------------
# Regression Plot
# -----------------------------

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.title("Actual vs Predicted Price")

plt.show()

print("\nTask Completed Successfully")