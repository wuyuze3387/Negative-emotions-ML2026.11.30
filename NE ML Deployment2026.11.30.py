import streamlit as st
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import io

# 加载模型
try:
    model = joblib.load('AdaBoost.pkl')
except FileNotFoundError:
    st.error("Model file 'AdaBoost.pkl' not found. Please upload the model file.")
    st.stop()

# 特征范围定义（截图部分，未改）
feature_names = [
    "Resilience", "Family support", "Psychological birth trauma", 
    "Intrapartum pain", "Postpartum pain"
]
feature_ranges = {
    "Resilience": {"min": 6, "max": 30, "default": 22},
    "Family support": {"min": 1, "max": 10, "default": 8},
    "Psychological birth trauma": {"min": 0, "max": 36, "default": 13},
    "Intrapartum pain": {"min": 0, "max": 10, "default": 6},
    "Postpartum pain": {"min": 0, "max": 10, "default": 6},
}

# Streamlit 界面（截图部分，未改）
st.title("Predicting Negative Emotions in Primiparous Women: An AdaBoost Model with SHAP Visualization")
st.header("Enter the following variable values:")

feature_values = {}
for feature, properties in feature_ranges.items():
    feature_values[feature] = st.number_input(
        label=f"{feature} ({properties['min']} - {properties['max']})",
        min_value=float(properties["min"]),
        max_value=float(properties["max"]),
        value=float(properties["default"]),
    )

# 转换为模型输入格式
features = pd.DataFrame([feature_values], columns=feature_names)

# 预测与 SHAP 可视化
if st.button("Predict"):
    try:
        # 1. 模型预测
        predicted_class = model.predict(features)[0]
        predicted_proba = model.predict_proba(features)[0]
        probability = predicted_proba[1] * 100

        st.subheader("Prediction Result:")
        if predicted_class == 1:
            st.error(f"High Risk! Predicted probability of Negative Emotions is **{probability:.2f}%**")
        else:
            st.success(f"Low Risk. Predicted probability of Negative Emotions is **{probability:.2f}%**")

        # 2. 计算 SHAP 值并绘图
        with st.spinner("Calculating SHAP values..."):
            # 统一使用新版 Explanation 对象，这是最稳健的方式
            explainer = shap.TreeExplainer(model)
            explanation = explainer(features)  # 返回 Explanation 对象

            fig = plt.figure(figsize=(15, 3))
            # 新版 API：直接传入单个样本的 Explanation 对象即可
            shap.plots.force(
                explanation[0],  # 对第一个样本绘图
                matplotlib=True,
                show=False
            )

            # 保存到内存
            buf = io.BytesIO()
            plt.savefig(buf, format="png", bbox_inches="tight", dpi=200)
            buf.seek(0)

            st.subheader("SHAP Force Plot Explanation")
            st.image(buf, caption="SHAP Force Plot", use_container_width=True)
            plt.close(fig)

    except Exception as e:
        # 如果 TreeExplainer 因模型是 Pipeline 而失败，则回退
        try:
            with st.spinner("Retrying with general explainer..."):
                background = shap.sample(features, 10) if len(features) > 10 else features
                explainer = shap.Explainer(model.predict_proba, background)
                explanation = explainer(features)

                fig = plt.figure(figsize=(15, 3))
                shap.plots.force(explanation[0], matplotlib=True, show=False)

                buf = io.BytesIO()
                plt.savefig(buf, format="png", bbox_inches="tight", dpi=200)
                buf.seek(0)

                st.subheader("SHAP Force Plot Explanation (Fallback)")
                st.image(buf, caption="SHAP Force Plot", use_container_width=True)
                plt.close(fig)
        except Exception as e2:
            st.error(f"An error occurred during prediction: {e2}")
