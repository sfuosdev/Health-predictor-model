# Prediction API

A FastAPI service with `GET /health` and `POST /predict`. These steps use the small test model in `tests/test_model.joblib`, not the final model.

## 1. Install dependencies (Linux)

Run these from the repository's top folder. On Debian or Ubuntu you may first need `sudo apt install python3-venv`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r src/api/requirements.txt
```

## 2. Start the API with the test model

```bash
MODEL_PATH=tests/test_model.joblib python -m uvicorn src.api.main:app --reload
```

The API runs at http://localhost:8000 (interactive docs at http://localhost:8000/docs). Leave this terminal open. In a second terminal, activate the same virtual environment (`source .venv/bin/activate`) and check it is ready:

```bash
curl http://localhost:8000/health
```

It should return `{"status":"ready", ...}`.

## 3. Send a prediction request

From the repository's top folder, in the second terminal:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"age_years": 50, "sex": 1, "height": 165, "weight": 70, "ap_hi": 150, "ap_lo": 90, "cholesterol": 3, "glucose": 1, "smoking": 0, "alcohol": 0, "physical_activity": 1}}'
```

The response looks like `{"prediction":"disease"}`. If a field is left out, the API returns a 422 error naming the missing field.

## 4. Run the smoke test

```bash
python tests/smoke_test.py
```

It checks `/health`, checks that `/predict` returns the same label as calling the model directly, and checks that a missing `ap_lo` is rejected.

## Using a different model

The model path comes from the `MODEL_PATH` environment variable. Without it, the API loads `results/final/model.joblib`. If the test model gives a scikit-learn version warning, regenerate it with `python tests/make_test_model.py`.

## Note

The feature names are the working schema from the team's frontend input list and may change once the schema is published.