import io

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

# ---------------- 配置 ----------------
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

# ---------------- 缓存资源 ----------------
@st.cache_resource
def load_model():
    return joblib.load("AdaBoost.pkl")

@st.cache_resource
def build_tree_explainer(model):
    try:
        return shap.TreeExplainer(model)
    except Exception:
        return None

def render_force_plot(explanation_row) -> bytes:
    fig = plt.figure(figsize=(15, 3))
    shap.plots.force(explanation_row, matplotlib=True, show=False)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return buf.getvalue()

def positive_class_index(model) -> int:
    """从 model.classes_ 中稳健地定位正类下标。"""
    classes = list(model.classes_)
    for target in (1, "1", True, "Yes", "yes", "Positive", "pos"):
        if target in classes:
            return classes.index(target)
    return len(classes) - 1  # 兜底：默认最后一列是正类

# ---------------- 页面 ----------------
st.title("Predicting Negative Emotions in Primiparous Women: "
         "An AdaBoost Model with SHAP Visualization")
st.header("Enter the following variable values:")

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file 'AdaBoost.pkl' not found. Please upload the model file.")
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

if st.button("Predict"):
    try:
        pos_idx = positive_class_index(model)
        predicted_proba = model.predict_proba(features)[0]
        probability = predicted_proba[pos_idx] * 100
        is_high_risk = predicted_proba[pos_idx] >= 0.5

        st.subheader("Prediction Result:")
        if is_high_risk:
            st.error(f"High Risk! Predicted probability of Negative Emotions "
                     f"is **{probability:.2f}%**")
        else:
            st.success(f"Low Risk. Predicted probability of Negative Emotions "
                       f"is **{probability:.2f}%**")

        with st.spinner("Calculating SHAP values..."):
            explanation, fallback_note = None, ""
            tree_explainer = build_tree_explainer(model)
            if tree_explainer is not None:
                try:
                    explanation = tree_explainer(features)
                except Exception:
                    explanation = None  # 例如模型是 Pipeline 时在此失败

            if explanation is None:
                # 注意：更稳妥的做法是用训练集抽样作为背景数据，
                # 单行输入作背景基线没有统计意义
                explainer = shap.Explainer(model.predict_proba, features)
                explanation = explainer(features)
                fallback_note = " (Fallback)"

            # 多输出（各类别概率）时，只取正类对应的输出再绘图
            if getattr(explanation.values, "ndim", 2) == 3:
                explanation = explanation[..., pos_idx]

            img_bytes = render_force_plot(explanation[0])

        st.subheader(f"SHAP Force Plot Explanation{fallback_note}")
        st.image(img_bytes, caption="SHAP Force Plot", use_container_width=True)

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
