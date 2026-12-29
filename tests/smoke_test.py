import os

import joblib
import pandas as pd
import requests

BASE_URL = "http://localhost:8000"

EXAMPLE = {
    "age_years": 50, "sex": 1, "height": 165, "weight": 70,
    "ap_hi": 150, "ap_lo": 90, "cholesterol": 3, "glucose": 1,
    "smoking": 0, "alcohol": 0, "physical_activity": 1,
}

health = requests.get(f"{BASE_URL}/health", timeout=10)
assert health.status_code == 200, health.text
print("/health OK:", health.json())

# Run the same example through the model directly.
# Uses the model file the API reports, unless MODEL_PATH is set.
model_path = os.environ.get("MODEL_PATH", health.json()["model_path"])
model = joblib.load(model_path)
expected = str(model.predict(pd.DataFrame([EXAMPLE]))[0])

good = requests.post(f"{BASE_URL}/predict", json={"features": EXAMPLE}, timeout=10)
assert good.status_code == 200, good.text
actual = good.json()["prediction"]
assert actual == expected, f"/predict returned {actual!r} but the model gives {expected!r}"
print("/predict OK, matches the model:", actual)

incomplete = {k: v for k, v in EXAMPLE.items() if k != "ap_lo"}
bad = requests.post(f"{BASE_URL}/predict", json={"features": incomplete}, timeout=10)
assert bad.status_code == 422, bad.status_code
print("Missing input rejected OK:", bad.json())