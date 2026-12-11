from pathlib import Path

import streamlit as st

from predict import PredictionError, build_request, predict

FRONTEND = Path(__file__).parent

st.set_page_config(
    page_title="Cardiovascular Health Predictor",
    page_icon=str(FRONTEND / "icon.png"),
)

st.image(str(FRONTEND / "logo.png"), width=320)
st.info("Sample data only: predictions are simulated and the API is not called.")

with st.form("example"):
    x = st.number_input("x", value=2, help="Example numeric input.")
    simulate_failure = st.checkbox("Simulate failure")
    submitted = st.form_submit_button("Predict")

# Everything below runs only when the form is submitted.
if submitted:
    features = {"x": x}
    request = build_request(features)
    try:
        response = predict(features, simulate_failure=simulate_failure)
    except PredictionError as err:
        st.error(f"Prediction failed: {err}")
    except Exception as err:  # unexpected errors still show readably
        st.error(f"Something went wrong: {err}")
    else:
        st.subheader("Result")
        col_in, col_out = st.columns(2)
        col_in.metric("Submitted x", x)
        col_out.metric("Prediction (sample)", response["prediction"])
        st.caption("SAMPLE DATA: not a real model output.")
        with st.expander("Request and response"):
            st.json({"request": request, "response": response})