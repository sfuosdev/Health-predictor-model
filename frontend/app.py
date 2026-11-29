import streamlit as st
st.title("Prototype app")

features = {"x": 2}

with st.form("example"):
    x = st.number_input("x", value = 2)
    submitted = st.form_submit_button("Predict")
    simulate_failure = st.checkbox("Simulate failure")


outcome = None
def predict_helper(features, simulate_failure = False):
    # Placeholder for prediction logic
    if simulate_failure:
        raise Exception("Simulated failure for testing purposes.")
    return {"prediction": "demo"} # Example prediction logic




if submitted:
    features = {"x": x}
    outcome = predict_helper(features)
    st.write(f"Prediction: {outcome}")

if simulate_failure:
    st.error("Simulating failure. Please check the logs for details.")