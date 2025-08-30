# %%writefile app.py

import streamlit as st
import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt
import numpy as np

# 모델과 샘플 데이터 로딩
with open("best_model.pkl", 'rb') as f:
  model = pickle.load(f)
df = pd.read_csv("data/boston.csv")
X = df.drop(columns=["PRICE"])

# Streamlit 페이지 설정
st.set_page_config(page_title="🏡 보스턴 집값 예측기", page_icon="🏡")
st.title("🏡 보스턴 집값 예측기")
st.markdown("특성을 입력하면 주택 가격을 예측하고, 해석 결과도 함께 보여줍니다.")

# 슬라이더 방식의 입력 폼 구성 (간단한 변수만 선택)
st.sidebar.header("입력 정보")
CRIM = st.sidebar.slider("범죄율 (CRIM)", float(X.CRIM.min()), float(X.CRIM.max()), float(X.CRIM.mean()))
RM = st.sidebar.slider("평균 방 수 (RM)", float(X.RM.min()), float(X.RM.max()), float(X.RM.mean()))
LSTAT = st.sidebar.slider("하위계층 비율 (LSTAT)", float(X.LSTAT.min()), float(X.LSTAT.max()), float(X.LSTAT.mean()))
PTRATIO = st.sidebar.slider("학생-교사 비율 (PTRATIO)", float(X.PTRATIO.min()), float(X.PTRATIO.max()), float(X.PTRATIO.mean()))
TAX = st.sidebar.slider("재산세율 (TAX)", float(X.TAX.min()), float(X.TAX.max()), float(X.TAX.mean()))

# 나머지 변수는 평균값으로 고정
input_data = pd.DataFrame([X.mean()])
input_data["CRIM"] = CRIM
input_data["RM"] = RM
input_data["LSTAT"] = LSTAT
input_data["PTRATIO"] = PTRATIO
input_data["TAX"] = TAX

# 예측 및 해석
if st.button("예측 실행"):
    pred = model.predict(input_data)[0]
    st.success(f"🏠 예측된 집값: **{pred:.2f} 천 달러**")

    # SHAP 해석 시각화
    st.markdown("### 📊 예측 해석 (SHAP)")
    explainer = shap.Explainer(model, X)
    shap_values = explainer(input_data)

    # Matplotlib 기반 그림 표시
    fig, ax = plt.subplots()
    shap.plots.waterfall(shap_values[0], show=False)
    st.pyplot(fig)

    # 입력값 표시
    st.markdown("### 📌 입력값 확인")
    st.write(input_data)

# Streamlit 기본 스타일 제거 (선택 사항)
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)
