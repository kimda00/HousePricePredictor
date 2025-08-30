import pandas as pd
import shap
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split

# 데이터/모델 로드
df = pd.read_csv("data/boston.csv")
X = df.drop(columns = ["PRICE"])
y = df["PRICE"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.2, random_state = 42
)

with open("models/best_model.pkl", "rb") as f:
    best_model = pickle.load(f)

# SHAP 해석
explainer = shap.Explainer(best_model, X_train) # 학습한 train set을 대상으로 예측 후 기준점 잡음
shap_values = explainer(X_test)

# SHAP 요약 그림
shap.summary_plot(shap_values, X_test, show=True)

# SHAP 워터폴 플롯
shap.plots.waterfall(shap_values[0], show=True)
