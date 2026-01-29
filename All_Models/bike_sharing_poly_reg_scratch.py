import numpy as np
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
from Data.data_preprocessing import load_and_preprocess

x,y = load_and_preprocess('Bike_Sharing_Demand/SeoulBikeData.csv')

# ===================== Standardize =====================
X = (x - x.mean(axis=0)) / x.std(axis=0)

y = y.to_numpy().reshape(-1, 1)
y = (y - y.mean()) / y.std()

# ===================== POLYNOMIAL FEATURES =====================
def poly_features(X, degree=2):
    X_poly = X.copy()
    for d in range(2, degree + 1):
        X_poly = np.hstack([X_poly, X ** d])
    return X_poly

degree = 2
X = poly_features(X, degree)

# ===================== SPLIT =====================
X_train, X_test, y_train, y_test = train_test_split( np.array(X), np.array(y), test_size=0.2, random_state=42)

# ===================== MODEL CHOICE =====================
model_type = "linear"   # "linear", "ridge", "lasso"

# ===================== INITIALIZE =====================
m, n = X_train.shape
w = np.zeros((n,1))
b = 0.0

lr = 0.001 # for gradient strength
epochs = 4000
alpha = 0.1   # regularization strength


# ===================== TRAIN =====================
for i in range(epochs):
    y_pred = X_train @ w + b # or np.dot(x,w)+b

    if model_type == "linear":
        cost = (1/(2*m)) * np.sum((y_pred - y_train)**2)
        dw = (1/m) * X_train.T @ (y_pred - y_train)
        db = (1/m) * np.sum(y_pred - y_train)
        
    elif model_type == "ridge":
        cost = (1/(2*m)) * np.sum((y_pred - y_train)**2) + (alpha/(2*m)) * np.sum(w**2)
        dw = (1/m) * X_train.T @ (y_pred - y_train) + (alpha/m) * w
        db = (1/m) * np.sum(y_pred - y_train)
        
    elif model_type == "lasso":
        cost = (1/(2*m)) * np.sum((y_pred - y_train)**2) + (alpha/m) * np.sum(np.abs(w))
        dw = (1/m) * X_train.T @ (y_pred - y_train) + (alpha/m) * np.sign(w)
        db = (1/m) * np.sum(y_pred - y_train)
        

    w -= lr * dw
    b -= lr * db


y_train_pred = X_train @ w + b
y_test_pred  = X_test @ w + b

train_r2 = r2_score(y_train, y_train_pred)
test_r2  = r2_score(y_test, y_test_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)


joblib.dump(
    {"w": w, "b": b},
    "Bike_Sharing_Demand/saved_models/polynomial_regression_scratch.pkl"
)

metrics = pd.DataFrame([{
    "Model": "polynomial Regression (scratch)",
    "Train_R2": train_r2,
    "Test_R2": test_r2,
    "Test_MAE": test_mae
}])

metrics.to_csv(
    "Bike_Sharing_Demand/results/polynomial_regression_scratch_metrics.csv",
    index=False
)
