import numpy as np
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

from xgboost import XGBRegressor

from Data.data_preprocessing import load_and_preprocess

x,y = load_and_preprocess('Bike_Sharing_Demand/SeoulBikeData.csv')

# ===================== SPLIT =====================
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# ===================== REAL XGBOOST =====================
model = XGBRegressor(
    n_estimators=800,        # number of trees
    learning_rate=0.05,     # shrinkage
    max_depth=8,            # tree depth
    min_child_weight=20,    # minimum hessian per leaf
    subsample=0.8,          # row sampling
    colsample_bytree=0.8,   # feature sampling
    reg_lambda=1.0,         # L2 regularization (λ)
    reg_alpha=0.0,          # L1 regularization (α)
    gamma=0.0,              # split penalty (γ)
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1               # Uses ALL CPU CORES
)

model.fit(X_train, y_train)

train_r2 = r2_score(y_train, model.predict(X_train))
test_r2 = r2_score(y_test, model.predict(X_test))
test_mae = mean_absolute_error(y_test, model.predict(X_test))

joblib.dump(model, "Bike_Sharing_Demand/saved_models/xgboost_sklearn.pkl")

metrics = pd.DataFrame([{
    "Model": "xgboost (sklearn)",
    "Train_R2": train_r2,
    "Test_R2": test_r2,
    "Test_MAE": test_mae
}])

metrics.to_csv(
    "Bike_Sharing_Demand/results/xgboost_sklearn_metrics.csv",
    index=False
)

