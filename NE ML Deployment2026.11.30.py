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

        # 2. 计算 SHAP 值
        with st.spinner("Calculating SHAP values..."):
            try:
                # 分支 A：树模型专用解释器（首选）
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(features)

                # 兼容不同类型的返回值并安全提取
                if isinstance(shap_values, list):
                    vals = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
                    exp_val = explainer.expected_value
                    expected_value = exp_val[1] if isinstance(exp_val, (list, np.ndarray)) and len(exp_val) > 1 else (exp_val[0] if isinstance(exp_val, (list, np.ndarray)) else exp_val)
                elif isinstance(shap_values, np.ndarray):
                    if len(shap_values.shape) == 3:
                        vals = shap_values[0, :, 1] if shap_values.shape[2] > 1 else shap_values[0, :, 0]
                    else:
                        vals = shap_values[0]
                    exp_val = explainer.expected_value
                    expected_value = exp_val[1] if isinstance(exp_val, (list, np.ndarray)) and len(exp_val) > 1 else (exp_val[0] if isinstance(exp_val, (list, np.ndarray)) else exp_val)
                else:
                    # 新版 Explanation 对象
                    vals = shap_values.values[0]
                    if len(vals.shape) > 1:
                        vals = vals[:, 1] if vals.shape[1] > 1 else vals[:, 0]
                    
                    base_vals = shap_values.base_values
                    if isinstance(base_vals, (list, np.ndarray)):
                        expected_value = base_vals[1] if len(base_vals) > 1 else base_vals[0]
                    else:
                        expected_value = base_vals

            except Exception:
                # 分支 B：通用解释器（回退方案）
                background = shap.sample(features, 10) if len(features) > 10 else features
                explainer = shap.Explainer(model.predict_proba, background)
                explanation = explainer(features)

                vals = explanation.values[0]
                if len(vals.shape) > 1:
                    vals = vals[:, 1] if vals.shape[1] > 1 else vals[:, 0]

                base_vals = explanation.base_values
                if isinstance(base_vals, (list, np.ndarray)):
                    expected_value = base_vals[1] if len(base_vals) > 1 else base_vals[0]
                else:
                    expected_value = base_vals

            # 绘制力图（关键修正：使用新版 shap.plots.force 接口）
            fig = plt.figure(figsize=(15, 3))
            shap.plots.force(
                base_value=expected_value,
                shap_values=vals,
                features=features.iloc[0],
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
