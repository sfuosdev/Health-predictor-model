import pandas as pd
import numpy as np
import json
import joblib
import os
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix

# Load dataset

# Project root (assuming this script is in the root directory)
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "hendrick-custodio"
    / "cleaned_dataset.csv"
)

print("Project root:", PROJECT_ROOT)
print("Dataset exists:", DATA_PATH.exists())

df = pd.read_csv(DATA_PATH)




# Establishes input features(X) and target()
X = df.drop(["cardio","id"], axis=1)
y = df["cardio"]

# Feature groups
numerical_features = ["age", "height", "weight", "ap_hi", "ap_lo"]
nominal_features = ["gender"]
ordinal_features = ["cholesterol", "gluc"]
binary_features = ["smoke", "alco", "active"]

# Training and test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    random_state=0,
    stratify=y
)

# --- Numerical preprocessing ---

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# --- Nominal preprocessing ---

nominal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# --- Ordinal preprocessing ---

ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent"))
])


# --- Binary preprocessing ---

binary_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent"))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("nominal", nominal_pipeline, nominal_features),
    ("ordinal", ordinal_pipeline, ordinal_features),
    ("binary", binary_pipeline, binary_features)
])

# Model
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(random_state=0))
])

# For when the final dataset arrives, replace above
# model = Pipeline([
#     ("classifier", LogisticRegression(random_state=0))
# ])

# Model Evaluation
model.fit(X_train, y_train)
predictions = model.predict(X_test)

macro_f1 = f1_score(y_test, predictions, average="macro")
cm = confusion_matrix(y_test, predictions, labels=model.classes_)

# Save model and results
os.makedirs("results/logistic_regression", exist_ok=True)

joblib.dump(model, "results/logistic_regression/model.joblib")

scorecard = {
    # Change out filepath once shared dataset comes
    "dataset": str(DATA_PATH),
    "split_version": "temporary_random_split",
    "class_labels": model.classes_.tolist(),
    "macro_f1": float(macro_f1),
    "confusion_matrix": cm.tolist(),
    "reproduction_command": "python train_logistic_regression.py"
}

with open("results/logistic_regression/validation.json", "w") as f:
    json.dump(scorecard, f, indent=4)

print("Macro-F1:", macro_f1)
print("Confusion matrix:")
print(cm)

# Test saved model
loaded_model = joblib.load(
    "results/logistic_regression/model.joblib"
)

example_input = X_test.iloc[:1]

test_prediction = loaded_model.predict(example_input)

# Print results

print("\n" + "=" * 45)
print("       LOGISTIC REGRESSION RESULTS")
print("=" * 45)

print(f"\nMacro-F1 Score: {macro_f1:.4f}")

print("\nConfusion Matrix:")
print("                 Predicted")
print("                 0       1")
print(f"Actual 0      {cm[0][0]:5}   {cm[0][1]:5}")
print(f"Actual 1      {cm[1][0]:5}   {cm[1][1]:5}")

print("\nExample Prediction:")
print(f"Predicted class: {test_prediction[0]}")
print(f"Actual class:    {y_test.iloc[0]}")

print("\nModel Artifacts:")
print("Saved pipeline: results/logistic_regression/model.joblib")
print("Scorecard:      results/logistic_regression/validation.json")

print("\n" + "=" * 45)