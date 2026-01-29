import pandas as pd

def load_and_preprocess(path):
    df = pd.read_csv(path)

    df = pd.get_dummies(df, drop_first=True)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.fillna(df.mean())

    x = df.drop(columns="Rented_Bike_Count")
    y = df["Rented_Bike_Count"]

    return x, y
