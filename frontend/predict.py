"""Prediction helper for the Streamlit prototype.

Draft 31 swaps the body of `predict` for a call to FastAPI.
The request and response shapes stay the same:

    request:  {"features": {"x": 2}}
    response: {"prediction": "demo"}
"""

SAMPLE_RESPONSE = {"prediction": "demo"}


class PredictionError(Exception):
    """Raised when a prediction cannot be produced."""


def build_request(features: dict) -> dict:
    """Wrap the form values in the request shape the API will expect."""
    return {"features": features}


def predict(features: dict, simulate_failure: bool = False) -> dict:
    """Return a sample prediction (simulated; no API call is made)."""
    if simulate_failure:
        raise PredictionError("Simulated failure: the prediction service did not respond.")
    return dict(SAMPLE_RESPONSE)