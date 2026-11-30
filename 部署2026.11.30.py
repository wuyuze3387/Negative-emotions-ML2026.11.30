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
st.title("Prediction Model with SHAP Visualization")
st.header("Enter the following feature values:")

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
        
        # 提取正类（负性情绪=1）的预测概率
        probability = predicted_proba[1] * 100

        # 显示预测结果
        st.subheader("Prediction Result:")
        if predicted_class == 1:
            st.error(f"High Risk! Predicted probability of Negative Emotions is **{probability:.2f}%**")
        else:
            st.success(f"Low Risk. Predicted probability of Negative Emotions is **{probability:.2f}%**")

        # 2. 计算 SHAP 值并生成力图 (修复核心报错)
        with st.spinner("Calculating SHAP values..."):
            # 为了兼容 AdaBoost，使用 KernelExplainer
            # 构造背景数据集（由于是单样本预测，用全0或均值矩阵作为背景即可）
            background = pd.DataFrame(np.zeros((10, len(feature_names))), columns=feature_names)
            
            # 定义预测函数
            predict_fn = lambda x: model.predict_proba(x)[:, 1]
            
            # 初始化解释器
            explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = explainer.shap_values(features)

            # 绘制 SHAP 力图
            fig = plt.figure(figsize=(15, 3))
            shap.force_plot(
                explainer.expected_value,
                shap_values[0],  # 取出第一个样本的 SHAP 值
                features.iloc[0],
                matplotlib=True,
                show=False
            )
            
            # 将图片保存到内存中，避免云端写入报错
            buf = io.BytesIO()
            plt.savefig(buf, format="png", bbox_inches="tight", dpi=300)
            buf.seek(0)
            
            # 在 Streamlit 中显示图片
            st.subheader("SHAP Force Plot Explanation")
            st.image(buf, caption="SHAP Force Plot", use_column_width=True)
            
            plt.close(fig) # 释放内存

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
