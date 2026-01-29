import numpy as np
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from Data.data_preprocessing import load_and_preprocess

x,y = load_and_preprocess('C:/Users/DELL/OneDrive/Desktop/Master ML/Projets/Bike-Sharing Demand/SeoulBikeData.csv')

# ===================== SPLIT =====================
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# ===================== SCALE =====================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===================== RBF KERNEL =====================
def rbf_kernel(X1, X2, gamma):
    X1_sq = np.sum(X1**2, axis=1).reshape(-1,1)
    X2_sq = np.sum(X2**2, axis=1).reshape(1,-1)
    dist = X1_sq + X2_sq - 2 * X1 @ X2.T
    return np.exp(-gamma * dist)

# ===================== SVR PARAMETERS =====================
C = 10.0
epsilon = 0.1
gamma = 0.1
tol = 1e-3
max_passes = 5

# ===================== INITIALIZE =====================
n = len(X_train)
alpha = np.zeros(n)
alpha_star = np.zeros(n)
b = 0.0

K = rbf_kernel(X_train, X_train, gamma)

# ===================== SMO LOOP =====================
passes = 0
while passes < max_passes:
    num_changed = 0

    for i in range(n):
        f_i = np.sum((alpha - alpha_star) * K[:, i]) + b
        E_i = f_i - y_train[i]

        # KKT violation?
        if (E_i > epsilon and alpha[i] > 0) or (E_i < -epsilon and alpha_star[i] > 0) or \
           (E_i < epsilon and alpha[i] < C) or (E_i > -epsilon and alpha_star[i] < C):

            j = np.random.choice([x for x in range(n) if x != i])

            f_j = np.sum((alpha - alpha_star) * K[:, j]) + b
            E_j = f_j - y_train[j]

            ai_old, ai_star_old = alpha[i], alpha_star[i]
            aj_old, aj_star_old = alpha[j], alpha_star[j]

            eta = K[i,i] + K[j,j] - 2*K[i,j]
            if eta <= 0:
                continue

            alpha[i] += (E_j - E_i) / eta
            alpha_star[i] += (E_i - E_j) / eta

            alpha[i] = np.clip(alpha[i], 0, C)
            alpha_star[i] = np.clip(alpha_star[i], 0, C)

            if abs(alpha[i] - ai_old) < tol:
                continue

            b1 = b - E_i \
                 - (alpha[i] - ai_old)*K[i,i] \
                 + (alpha_star[i] - ai_star_old)*K[i,i] \
                 - (alpha[j] - aj_old)*K[i,j] \
                 + (alpha_star[j] - aj_star_old)*K[i,j]

            b2 = b - E_j \
                 - (alpha[i] - ai_old)*K[i,j] \
                 + (alpha_star[i] - ai_star_old)*K[i,j] \
                 - (alpha[j] - aj_old)*K[j,j] \
                 + (alpha_star[j] - aj_star_old)*K[j,j]

            b = (b1 + b2) / 2
            num_changed += 1

    if num_changed == 0:
        passes += 1
    else:
        passes = 0

# ===================== PREDICT =====================
K_test = rbf_kernel(X_test, X_train, gamma)
y_pred = (alpha - alpha_star) @ K_test.T + b

print("TRUE SVR R²:", r2_score(y_test, y_pred))
print("TRUE SVR MAE:", mean_absolute_error(y_test, y_pred))
