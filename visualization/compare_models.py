import os
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = "Bike_Sharing_Demand/results"

# ===================== LOAD ALL METRICS =====================
dfs = []

for file in os.listdir(RESULTS_DIR):
    if file.endswith(".csv"):
        df = pd.read_csv(os.path.join(RESULTS_DIR, file))
        dfs.append(df)

metrics = pd.concat(dfs, ignore_index=True)

# ===================== SORT BY TEST R² =====================
metrics = metrics.sort_values("Test_R2", ascending=False)

print(metrics)

# ===================== BAR PLOT (TEST R²) =====================
plt.figure(figsize=(10,6))
plt.bar(metrics["Model"], metrics["Test_R2"])
plt.ylabel("Test R²")
plt.title("Model Comparison — Seoul Bike Demand")
plt.xticks(rotation=30, ha="right")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# ===================== BAR PLOT (MAE) =====================
plt.figure(figsize=(10,6))
plt.bar(metrics["Model"], metrics["Test_MAE"])
plt.ylabel("Test MAE")
plt.title("Model Comparison — MAE (Lower is Better)")
plt.xticks(rotation=30, ha="right")
plt.grid(axis="y")
plt.tight_layout()
plt.show()
