import numpy as np
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
from Data.data_preprocessing import load_and_preprocess

x,y = load_and_preprocess('Bike_Sharing_Demand/SeoulBikeData.csv')

# before gradient we must normalize
X = (x-x.mean(axis=0))/(x.std(axis=0))

y = y.to_numpy().reshape(-1, 1)
y = (y - y.mean()) / y.std()

x_train, x_test, y_train, y_test = train_test_split(np.array(X), np.array(y), test_size=0.2, random_state=42)
# m for samples ,n for feature 
m,n = x_train.shape

w = np.zeros((n, 1))   # weights
b = 0.0               # bias
learning_rate = 0.1
epochs = 2000
lambda_reg = 0.1 

#predict value
def y_pred(w,x,b):
    return x @ w + b  # or np.dot(x,w)+b

#cost function (mse) +ridge
def cost_func(y,y_pred):
    return (1/(2*m))*(np.sum((y_pred-y)**2))+((lambda_reg / (2 * m)) * np.sum(w ** 2))

#gradient (batch gradient)
def gradient(x,y_pred,y):
    dw=(1/m)*np.dot(x.T,(y_pred-y))+(lambda_reg / m) * w
    db=(1/m)*np.sum(y_pred-y)
    return dw,db

#epoch loop with gradient updation

for i in range(epochs):

    y_p = y_pred(w,x_train,b)

    cost = cost_func(y_train,y_p)

    dw,db = gradient(x_train,y_p,y_train)

    w = w - learning_rate * dw
    b = b - learning_rate * db

    if i % 100 == 0:
        print(f"Epoch {i} | Cost: {cost:.4f}")


y_train_pred = y_pred(w, x_train, b)
y_test_pred  = y_pred(w, x_test, b)

train_r2 = r2_score(y_train, y_train_pred)
test_r2  = r2_score(y_test, y_test_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)


joblib.dump(
    {"w": w, "b": b},
    "Bike_Sharing_Demand/saved_models/linear_regression_scratch.pkl"
)

metrics = pd.DataFrame([{
    "Model": "Linear Regression (scratch)",
    "Train_R2": train_r2,
    "Test_R2": test_r2,
    "Test_MAE": test_mae
}])

metrics.to_csv(
    "Bike_Sharing_Demand/results/linear_regression_scratch_metrics.csv",
    index=False
)
