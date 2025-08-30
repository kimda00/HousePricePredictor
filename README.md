#  Boston House Price Prediction

보스턴 주택 가격을 예측하는 머신러닝 프로젝트  
**SHAP(Shapley Additive Explanations)** 을 활용한 예측 결과 해석  
**Streamlit**을 이용하여 간단한 웹 애플리케이션 형태로 구현

##  1. 사용 모델
- **Linear Regression**
- **Random Forest**
- **XGBoost**

## 2.  Feature 설명

| 컬럼명     | 설명 |
|-----------|-------------------------------------------------------------|
| CRIM      | 자치시(town)별 1인당 범죄율 |
| ZN        | 25,000 평방피트를 초과하는 거주지역의 비율 |
| INDUS     | 비소매상업지역이 점유하고 있는 토지의 비율 |
| CHAS      | 찰스강 인접 여부 (강의 경계에 위치하면 1, 아니면 0) |
| NOX       | 10ppm 당 일산화질소 농도 |
| RM        | 주택 1가구당 평균 방의 개수 |
| AGE       | 1940년 이전에 건축된 소유주택의 비율 |
| DIS       | 보스턴 5대 직업센터까지의 가중 거리 |
| RAD       | 방사형 고속도로 접근성 지수 |
| TAX       | 10,000달러 당 재산세율 |
| PTRATIO   | 자치시(town)별 학생/교사 비율 |
| B         | 1000(Bk - 0.63)^2 (Bk: 자치시별 흑인의 비율) |
| LSTAT     | 모집단의 하위 계층 비율(%) |
| PRICE     | 주택 가격의 중앙값 ($1,000 단위) |

## 3. 실행 방법 (Streamlit 앱)
   ```bash
   git clone https://github.com/계정명/레포명.git
   cd 레포명
   pip install -r requirements.txt
   streamlit run app.py
