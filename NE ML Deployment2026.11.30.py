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

# 特征范围定义（请确保这些范围与你本地训练数据一致）  ← 截图部分，未改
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

# Streamlit 界面  ← 截图部分，未改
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

# 转换为模型输入格式（列名必须与训练时严格一致）
features = pd.DataFrame([feature_values], columns=feature_names)

# 预测与 SHAP 可视化
if st.button("Predict"):
    try:
        # 1. 模型预测
        predicted_class = model.predict(features)[0]
        predicted_proba = model.predict_proba(features)[0]
        # 结局变量是 0/1 二分类，取索引 1 代表正类（发生负性情绪）的概率
        probability = predicted_proba[1] * 100

        st.subheader("Prediction Result:")
        if predicted_class == 1:
            st.error(f"High Risk! Predicted probability of Negative Emotions is **{probability:.2f}%**")
        else:
            st.success(f"Low Risk. Predicted probability of Negative Emotions is **{probability:.2f}%**")

        # 2. 计算 SHAP 值
        with st.spinner("Calculating SHAP values..."):
            # 优先使用 TreeExplainer（针对树模型优化，速度最快，老师模板也是这么写的）
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(features)

                # 二分类：取正类（类别 1）的 SHAP 值和基准值
                if isinstance(shap_values, list):
                    vals = shap_values[1][0]
                    expected_value = explainer.expected_value[1]
                else:
                    # 新版 SHAP 可能返回 3D 数组 (n_samples, n_features, n_classes)
                    vals = shap_values[0, :, 1]
                    expected_value = (
                        explainer.expected_value[1]
                        if isinstance(explainer.expected_value, (list, np.ndarray))
                        else explainer.expected_value
                    )
            except Exception:
                # 如果模型是 Pipeline（TreeExplainer 不支持），回退到你原来的通用方案
                background = shap.sample(features, 10) if len(features) > 10 else features
                explainer = shap.Explainer(model.predict_proba, background)
                shap_values = explainer(features)

                vals = shap_values.values[0]
                if len(vals.shape) > 1:
                    vals = vals[:, 1]  # 取正类

                expected_value = (
                    explainer.expected_value[1]
                    if isinstance(explainer.expected_value, (list, np.ndarray))
                    else explainer.expected_value
                )

            # 绘制力图
            fig = plt.figure(figsize=(15, 3))
            shap.force_plot(
                expected_value,
                vals,
                features.iloc[0],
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
        st.error(f"An error occurred during prediction: {e}")
