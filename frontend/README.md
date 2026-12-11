<p align="center"><img src="logo.png" alt="Cardiovascular Health Predictor" width="320"></p>

# Cardiovascular Health Predictor (Prototype)

A Streamlit form that takes example inputs and shows a clearly labelled
**sample** prediction. It runs fully offline, so you can try it while the
FastAPI backend is still being built.

## Quick start

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r frontend/requirements.txt
python -m streamlit run frontend/app.py
```

Open http://localhost:8501 in your browser.

## How to use it

1. Change the value of `x` (it starts at 2).
2. Press **Predict**. The submitted value appears beside the sample prediction.
3. Tick **Simulate failure** and press Predict to see the error message.

Nothing is sent or calculated until you press Predict.

## Project layout

```
frontend/
  app.py            Streamlit form and display
  predict.py        Prediction helper (simulated for now)
  requirements.txt  Frontend dependencies
  assets/           Official logo (logo.png) and page icon (icon.png)
.streamlit/
  config.toml       Theme colours matching the logo
```

## Request and response shapes

Request:

```json
{"features": {"x": 2}}
```

Sample response:

```json
{"prediction": "demo"}
```

## For developers

- `predict()` in `frontend/predict.py` is the only place that produces a
  prediction. To connect FastAPI (draft 31), replace its body with an HTTP
  call that sends `build_request(features)` and returns the JSON response.
  `app.py` does not need to change.
- When the real input schema is published, replace `x` with its field names,
  types, and example values in the form and in the `features` dictionary.
- Raise `PredictionError` for any failure you want shown to the user.

## Troubleshooting

- **`No module named streamlit`**: activate your virtual environment and
  re-run the install command.
- **Port already in use**: run with `--server.port 8502`.
- **Command not found**: use `python -m streamlit run ...` rather than `streamlit run ...`.