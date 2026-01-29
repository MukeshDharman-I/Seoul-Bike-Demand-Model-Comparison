import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from Data.data_preprocessing import load_and_preprocess

x,y = load_and_preprocess('Bike_Sharing_Demand/SeoulBikeData.csv')

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# ===================== RANDOM FOREST =====================
model = RandomForestRegressor(
    n_estimators=300,        # number of trees
    max_depth=15,           # control overfitting
    min_samples_leaf=10,    # smooth predictions
    random_state=42,
    n_jobs=-1               # use all CPU cores
)

model.fit(X_train, y_train)

train_r2 = r2_score(y_train, model.predict(X_train))
test_r2 = r2_score(y_test, model.predict(X_test))
test_mae = mean_absolute_error(y_test, model.predict(X_test))

joblib.dump(model, "Bike_Sharing_Demand/saved_models/random_forest_sklearn.pkl")

metrics = pd.DataFrame([{
    "Model": "random forest (sklearn)",
    "Train_R2": train_r2,
    "Test_R2": test_r2,
    "Test_MAE": test_mae
}])

metrics.to_csv(
    "Bike_Sharing_Demand/results/random_forest_sklearn_metrics.csv",
    index=False
)
