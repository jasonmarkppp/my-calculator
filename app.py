import streamlit as st
import pandas as pd
import joblib
import traceback
import os

# 设置网页标题
st.set_page_config(page_title="模型预测计算器", page_icon="🧮")
st.title("🧮 临床指标预测计算器")

# 第一关排错：检查模型文件到底在不在
if not os.path.exists('LGBMClassifier12245620.pkl'):
    st.error("❌ 找不到模型文件！请检查 `LGBMClassifier12245620.pkl` 这个文件是不是和 `app.py` 放在了同一个文件夹（E:\\jisuanqi）下，并且名字一个字都没错。")
    st.stop()

# 第二关排错：捕获版本冲突等加载错误
try:
    @st.cache_resource
    def load_model():
        return joblib.load('LGBMClassifier12245620.pkl')
    
    model = load_model()
    st.success("✅ 模型加载成功！底层的运行环境没有问题。")
except Exception as e:
    st.error("❌ 模型加载失败！大概率是由于库的版本不匹配导致的。详细报错如下：")
    st.code(traceback.format_exc(), language="python")
    st.stop()

st.write("请在下方调整各项生理指标，点击计算即可获取预测结果。")

# 构建网页输入表单
col1, col2 = st.columns(2)

with col1:
    oasis = st.number_input("OASIS 评分", min_value=0.0, max_value=100.0, value=35.0)
    heart_rate = st.number_input("心率 (Heart Rate)", min_value=0.0, max_value=300.0, value=80.0)
    spo2 = st.number_input("血氧饱和度 (SpO2)", min_value=0.0, max_value=100.0, value=95.0)
    admission_age = st.number_input("入院年龄", min_value=0.0, max_value=120.0, value=60.0)
    po2fio2ratio = st.number_input("氧合指数 (PO2/FiO2)", min_value=0.0, max_value=500.0, value=200.0)

with col2:
    aki = st.selectbox("急性肾损伤 (AKI)", options=[0, 1])
    vent_mode = st.selectbox("入ICU时的通气模式", options=[0, 1, 2])
    ph = st.number_input("酸碱度 (pH)", min_value=6.0, max_value=8.0, value=7.35, format="%.2f")
    resp_rate = st.number_input("呼吸频率 (Resp Rate)", min_value=0.0, max_value=100.0, value=18.0)
    sofa = st.number_input("SOFA 评分", min_value=0.0, max_value=24.0, value=5.0)

# 计算按钮
if st.button("🚀 开始计算"):
    input_data = pd.DataFrame([{
        'oasis': oasis,
        'heart_rate': heart_rate,
        'spo2': spo2,
        'admission_age': admission_age,
        'po2fio2ratio': po2fio2ratio,
        'aki': aki,
        'vent_mode_at_icu_admission': vent_mode,
        'ph': ph,
        'resp_rate': resp_rate,
        'sofa': sofa
    }])
    
    # 因为版本差异，有时候 DataFrame 会报列名错误，这里做个防护
    try:
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        st.divider()
        st.subheader("📊 预测结果")
        if prediction == 1:
            st.error(f"⚠️ **预测类别为：1 (高风险/阳性)**")
            st.write(f"概率评估：**{probability:.2%}**")
        else:
            st.success(f"✅ **预测类别为：0 (低风险/阴性)**")
            st.write(f"概率评估：**{1 - probability:.2%}**")
    except Exception as predict_error:
        st.error("❌ 预测时发生错误，可能是数据特征名称与模型不符：")
        st.code(traceback.format_exc(), language="python")