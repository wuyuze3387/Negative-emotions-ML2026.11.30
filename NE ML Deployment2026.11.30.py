import io
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
import numpy as np

# ==================== 1. Global Configuration ====================
FEATURE_NAMES = [
    "Resilience", "Family support", "Psychological birth trauma",
    "Intrapartum pain", "Postpartum pain",
]

FEATURE_RANGES = {
    "Resilience": {"min": 6, "max": 30, "default": 22},
    "Family support": {"min": 1, "max": 10, "default": 8},
    "Psychological birth trauma": {"min": 0, "max": 36, "default": 13},
    "Intrapartum pain": {"min": 0, "max": 10, "default": 6},
    "Postpartum pain": {"min": 0, "max": 10, "default": 6},
}

# ==================== 2. Cached Resource Loading ====================
@st.cache_resource
def load_model():
    return joblib.load("AdaBoost.pkl")

@st.cache_data
def load_background_data():
    try:
        df = pd.read_csv("background_data.csv")
        return df[FEATURE_NAMES].copy()
    except Exception as e:
        st.error(f"Failed to load background_data.csv. Error: {e}")
        st.stop()

def render_force_plot(explanation_row) -> bytes:
    fig = plt.figure(figsize=(18, 4))
    shap.plots.force(explanation_row, matplotlib=True, show=False)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return buf.getvalue()

# ==================== 3. Page UI Rendering ====================
st.title("Predicting Negative Emotions in Primiparous Women: An AdaBoost Model with SHAP Visualization")
st.header("Enter the following variable values:")

try:
    model = load_model()
    background_data = load_background_data()
except Exception as e:
    st.error(f"Initialization failed: {e}")
    st.stop()

feature_values = {}
for feature in FEATURE_NAMES:
    p = FEATURE_RANGES[feature]
    feature_values[feature] = st.number_input(
        label=f"{feature} ({p['min']} - {p['max']})",
        min_value=float(p["min"]),
        max_value=float(p["max"]),
        value=float(p["default"]),
        step=1.0,
    )

features = pd.DataFrame([feature_values], columns=FEATURE_NAMES)

# ==================== 4. Prediction & Explanation Logic ====================
if st.button("Predict"):
    try:
        predicted_proba = model.predict_proba(features)[0]
        probability = predicted_proba[1] * 100
        is_high_risk = probability >= 50.0

        st.subheader("Prediction Result:")
        if is_high_risk:
            st.error(f"High Risk! Predicted probability of Negative Emotions is **{probability:.2f}%**")
        else:
            st.success(f"Low Risk. Predicted probability of Negative Emotions is **{probability:.2f}%**")

        with st.spinner("Calculating SHAP values based on background data..."):
            explainer = shap.Explainer(model.predict_proba, background_data)
            explanation = explainer(features)

            if getattr(explanation.values, "ndim", 2) == 3:
                explanation = explanation[:, :, 1]

            explanation_row = explanation[0]
            explanation_row.feature_names = FEATURE_NAMES
            
            img_bytes = render_force_plot(explanation_row)

        st.subheader("SHAP Force Plot Explanation:")
        st.image(img_bytes, caption="SHAP Force Plot", use_container_width=True)

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
