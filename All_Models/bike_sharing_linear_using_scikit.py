import numpy as np
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
from Data.data_preprocessing import load_and_preprocess

x,y = load_and_preprocess('Bike_Sharing_Demand/SeoulBikeData.csv')

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()

model.fit(x_train, y_train)

train_r2 = r2_score(y_train, model.predict(x_train))
test_r2 = r2_score(y_test, model.predict(x_test))
test_mae = mean_absolute_error(y_test, model.predict(x_test))

joblib.dump(model, "Bike_Sharing_Demand/saved_models/linear_regression_sklearn.pkl")

metrics = pd.DataFrame([{
    "Model": "Linear regression (sklearn)",
    "Train_R2": train_r2,
    "Test_R2": test_r2,
    "Test_MAE": test_mae
}])

metrics.to_csv(
    "Bike_Sharing_Demand/results/linear_regression_sklearn_metrics.csv",
    index=False
)
