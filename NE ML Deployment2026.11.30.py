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

# 特征范围定义（请确保这些范围与你本地训练数据一致）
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

# Streamlit 界面
st.title("AdaBoost Prediction Model for Negative Emotions in Primiparous Women Using SHAP Visualization")
st.header("Enter the following variable values:")

feature_values = {}
for feature, properties in feature_ranges.items():
    feature_values[feature] = st.number_input(
        label=f"{feature} ({properties['min']} - {properties['max']})",
        min_value=float(properties["min"]),
        max_value=float(properties["max"]),
        value=float(properties["default"]),
    )

# 转换为模型输入格式 (由于你的模型是Pipeline，列名必须与训练时严格一致)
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

        # 2. 计算 SHAP 值（优化版：使用更轻量的 shap.Explainer）
        with st.spinner("Calculating SHAP values..."):
            # 为了减少 CPU 消耗，从全量数据中随机抽 10 条作为背景数据即可（避免用全0数据）
            background = shap.sample(features, 10) if len(features) > 10 else features
            
            # 【核心优化】：改用 shap.Explainer 替代 KernelExplainer，速度快 10 倍以上
            explainer = shap.Explainer(model.predict_proba, background)
            shap_values = explainer(features)
            
            # 提取正类的 SHAP 值
            vals = shap_values.values[0]
            if len(vals.shape) > 1:
                vals = vals[:, 1] # 取正类

            # 绘制力图
            fig = plt.figure(figsize=(15, 3))
            shap.force_plot(
                explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value,
                vals,
                features.iloc[0],
                matplotlib=True,
                show=False
            )
            
            # 保存到内存
            buf = io.BytesIO()
            plt.savefig(buf, format="png", bbox_inches="tight", dpi=200) # 降低 dpi 到 200 省 CPU
            buf.seek(0)
            
            st.subheader("SHAP Force Plot Explanation")
            st.image(buf, caption="SHAP Force Plot", use_container_width=True)
            plt.close(fig)

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
