import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
import pickle

# 데이터 로딩
df = pd.read_csv('data/boston.csv')
X = df.drop(columns = ["PRICE"])
y = df["PRICE"]

# 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.2, random_state = 42
)

# 모델 학습 및 성능 비교
models = {
    "LinearRegression": LinearRegression(),
    "RandomForestRegressor": RandomForestRegressor(),
    "XGBRegressor": XGBRegressor()
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test,preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test,preds) # ?? r2가 뭐더라?
    results.append((name, rmse, r2))
    print(f"{name} : RMSE = {rmse}, R2 = {r2: .2f}")

# model selection by rmse
best_model = ''
best_score = 99999
for result in results:
    if result[1] < best_score:
        best_score = result[1]
        best_model = result[0]
print(f"Best model: {best_model}")

# best 모델 저장
best_model = models[best_model]
with open("models/best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)


