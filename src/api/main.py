"""FastAPI prediction service: GET /health and POST /predict."""
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Model path can be changed without touching the endpoint
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "results/final/model.joblib"))

# CHANGE: replace with the published input schema (field name -> type)
SCHEMA = {
    "age_years": float,
    "sex": int,
    "height": float,
    "weight": float,
    "ap_hi": int,
    "ap_lo": int,
    "cholesterol": int,
    "glucose": int,
    "smoking": int,
    "alcohol": int,
    "physical_activity": int,
}

app = FastAPI(title="Health predictor API")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class PredictRequest(BaseModel):
    features: dict


class PredictResponse(BaseModel):
    prediction: str


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded from {MODEL_PATH}")
    return {"status": "ready", "model_path": str(MODEL_PATH)}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    missing = [name for name in SCHEMA if name not in request.features]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required feature(s): {', '.join(missing)}",
        )

    row = {}
    for name, kind in SCHEMA.items():
        try:
            row[name] = kind(request.features[name])
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=422, detail=f"Feature '{name}' must be a {kind.__name__}"
            )

    prediction = model.predict(pd.DataFrame([row]))[0]
    return {"prediction": str(prediction)}