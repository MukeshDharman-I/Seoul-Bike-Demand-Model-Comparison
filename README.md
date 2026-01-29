# 🚲 Seoul Bike Demand Prediction — Model Comparison Study

## Why this project?
While searching on Google for **“real machine learning problems to solve”**, I came across the **Seoul Bike Sharing Demand** dataset.  
At first, it looked like a standard regression task — but instead of solving it with one model and moving on, I turned it into an experiment:

> **Which machine learning model actually performs best on this real-world tabular dataset?**

This project is the result of that exploration.

---

## What I did
- Cleaned and preprocessed real-world tabular data  
- Implemented **multiple regression models**  
- Trained models using a **consistent train–test split**  
- Evaluated models using **R² and MAE**  
- Compared results visually to make a **data-driven model choice**  
- Implemented **some models from scratch** to understand internals  

---

## Models Compared
- Linear Regression (scratch & sklearn)
- Polynomial Regression (scratch & sklearn)
- Support Vector Regression (scratch & sklearn)
- Decision Tree Regressor (scratch & sklearn)
- Random Forest Regressor (scratch & sklearn)
- **XGBoost (final model)**

> Scratch implementations were done for learning purposes, not production use.

---

## 🏆 Key Result: XGBoost Wins
After comparing all models on unseen test data:

**XGBoost consistently achieved the best generalization performance.**

This aligns with common industry practice, where boosting methods dominate **structured / tabular datasets**.

| Model | Test R² (approx.) |
|------|--------------------|
| Linear Regression | ~0.62 |
| poly Regression   | ~0.68 |
| SVR               | ~0.73 |
| Decision Tree     | ~0.79 |
| Random Forest     | ~0.84 |
| **XGBoost**  | **~0.87+** |

---

## 📊 Visualization
The project includes a **central comparison visualization** showing:
- Test R² across all models
- Test MAE across all models  

This makes the performance difference — and the choice of XGBoost — immediately clear.

📁 See the `visualization/` folder for plots.

---

## 🛠 Tech Stack
- Python
- joblib
- NumPy, Pandas  
- scikit-learn  
- XGBoost  
- Matplotlib  

---

### Final Note
This project is less about *using* machine learning models and more about **comparing them properly**, understanding their behavior, and choosing the **right model based on evidence**.
