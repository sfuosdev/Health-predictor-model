"""Make a throwaway model for testing the API (NOT the real model)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

FEATURES = [
    "age_years", "sex", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "glucose", "smoking", "alcohol", "physical_activity",
]

rng = np.random.default_rng(0)
n = 200
data = pd.DataFrame({
    "age_years": rng.integers(30, 70, n),
    "sex": rng.integers(1, 3, n),
    "height": rng.integers(150, 190, n),
    "weight": rng.integers(50, 110, n),
    "ap_hi": rng.integers(100, 170, n),
    "ap_lo": rng.integers(60, 100, n),
    "cholesterol": rng.integers(1, 4, n),
    "glucose": rng.integers(1, 4, n),
    "smoking": rng.integers(0, 2, n),
    "alcohol": rng.integers(0, 2, n),
    "physical_activity": rng.integers(0, 2, n),
})[FEATURES]

# Made-up rule so the model learns something: high pressure or cholesterol -> "disease"
labels = np.where((data["ap_hi"] > 140) | (data["cholesterol"] == 3), "disease", "no_disease")

model = LogisticRegression(max_iter=1000).fit(data, labels)
joblib.dump(model, "tests/test_model.joblib")
print("Saved tests/test_model.joblib")