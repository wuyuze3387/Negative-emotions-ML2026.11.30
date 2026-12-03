import io
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
import numpy as np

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
# 中文标签映射，匹配你的截图
FEATURE_LABELS = {
    "Resilience": "韧性",
    "Family support": "家庭支持",
    "Psychological birth trauma": "心理性分娩创伤",
    "Intrapartum pain": "产中疼痛",
    "Postpartum pain": "产后疼痛"
}

# ---------------- 缓存资源 ----------------
@st.cache_resource
def load_model():
    return joblib.load("AdaBoost.pkl")

def render_force_plot(explanation_row) -> bytes:
    fig = plt.figure(figsize=(15, 3))
    # 新版 API：直接传入 Explanation 对象
    shap.plots.force(explanation_row, matplotlib=True, show=False)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return buf.getvalue()

def get_classes(model):
    """稳健地提取模型类别列表，兼容 Pipeline。"""
    if hasattr(model, 'classes_'):
        return list(model.classes_)
    elif hasattr(model, 'steps'):
        final_estimator = model.steps[-1][1]
        if hasattr(final_estimator, 'classes_'):
            return list(final_estimator.classes_)
    return [0, 1] # 默认兜底

def positive_class_index(model) -> int:
    """从模型类别中定位正类（1）的下标。"""
    classes = get_classes(model)
    for target in (1, "1", True, "Yes", "yes", "Positive", "pos"):
        if target in classes:
            return classes.index(target)
    return len(classes) - 1

# ---------------- 页面 ----------------
st.title("预测初产女性的负面情绪：结合SHAP可视化的AdaBoost模型")
st.header("输入以下变量值：")

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file 'AdaBoost.pkl' not found. Please upload the model file.")
    st.stop()

feature_values = {}
for feature in FEATURE_NAMES:
    p = FEATURE_RANGES[feature]
    feature_values[feature] = st.number_input(
        label=f"{FEATURE_LABELS.get(feature, feature)} ({p['min']} - {p['max']})",
        min_value=float(p["min"]),
        max_value=float(p["max"]),
        value=float(p["default"]),
        step=1.0,
    )

features = pd.DataFrame([feature_values], columns=FEATURE_NAMES)

if st.button("预测"):
    try:
        # 1. 模型预测与界面显示
        pos_idx = positive_class_index(model)
        predicted_proba = model.predict_proba(features)[0]
        probability = predicted_proba[pos_idx] * 100
        is_high_risk = predicted_proba[pos_idx] >= 0.5

        st.subheader("预测结果：")
        if is_high_risk:
            st.error(f"风险高。负面情绪的预测概率为 **{probability:.2f}%**")
        else:
            st.success(f"风险低。负面情绪的预测概率为 **{probability:.2f}%**")

        # 2. SHAP 计算与力图绘制
        with st.spinner("正在计算 SHAP 值..."):
            # 由于模型是 Pipeline，使用通用的 Explainer
            # 以当前单条输入作为背景数据（快速出图）
            explainer = shap.Explainer(model.predict_proba, features)
            explanation = explainer(features)

            # 如果是二分类，SHAP 会为两个类别都生成解释，这里只取正类
            if getattr(explanation.values, "ndim", 2) == 3:
                explanation = explanation[..., pos_idx]

            # 取出当前样本（第一行）的解释对象
            explanation_row = explanation[0]
            
            # 渲染为图片
            img_bytes = render_force_plot(explanation_row)

        st.subheader("SHAP 力图解释：")
        st.image(img_bytes, caption="SHAP Force Plot", use_container_width=True)

    except Exception as e:
        st.error(f"预测过程中发生错误: {e}")
