import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.linear_model import Ridge


df = pd.read_csv('Bike_Sharing_Demand/SeoulBikeData.csv')

df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

df['Day'] = df['Date'].dt.day
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year

df = df.drop(columns = ['Date'])


df = pd.get_dummies(
    df,
    columns=['Seasons', 'Holiday', 'Functioning Day'],
    drop_first=True
)

x = df.drop(columns=['Rented_Bike_Count']).values
y = df[['Rented_Bike_Count']].values.reshape(-1,1)

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

poly = PolynomialFeatures(degree=2, include_bias=False)


x_train = poly.fit_transform(X_train)
x_test = poly.transform(X_test)


model = LinearRegression()
"""model = Ridge(alpha=1.0)"""

model.fit(x_train, y_train)

train_r2 = r2_score(y_train, model.predict(x_train))
test_r2 = r2_score(y_test, model.predict(x_test))
test_mae = mean_absolute_error(y_test, model.predict(x_test))

joblib.dump(model, "Bike_Sharing_Demand/saved_models/polynomial_regression_sklearn.pkl")

metrics = pd.DataFrame([{
    "Model": "polynomial regression (sklearn)",
    "Train_R2": train_r2,
    "Test_R2": test_r2,
    "Test_MAE": test_mae
}])

metrics.to_csv(
    "Bike_Sharing_Demand/results/polynomial_regression_sklearn_metrics.csv",
    index=False
)
