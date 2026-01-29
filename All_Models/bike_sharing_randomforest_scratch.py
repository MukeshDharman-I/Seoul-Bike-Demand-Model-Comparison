import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from joblib import Parallel, delayed
import joblib
import multiprocessing
from Data.data_preprocessing import load_and_preprocess

x,y = load_and_preprocess('Bike_Sharing_Demand/SeoulBikeData.csv')

X_train, X_test, y_train, y_test = train_test_split(np.array(x),np.array(y), test_size=0.2, random_state=42)

# ===================== TREE NODE =====================
class TreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

# ===================== DECISION TREE =====================
class DecisionTreeRegressorScratch:
    def __init__(self, max_depth=8, min_samples_split=20, max_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.root = None

    def fit(self, X, y):
        self.root = self._build_tree(X, y, depth=0)
        return self

    def _build_tree(self, X, y, depth):
        n_samples, n_features = X.shape

        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or np.var(y) == 0
        ):
            return TreeNode(value=np.mean(y))

        features = np.arange(n_features)
        if self.max_features is not None:
            features = np.random.choice(
                features, self.max_features, replace=False
            )

        best_feature, best_thresh, best_loss = None, None, float("inf")

        for feature in features:
            thresholds = np.unique(X[:, feature])
            for thresh in thresholds:
                left_mask = X[:, feature] <= thresh
                right_mask = ~left_mask

                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue

                y_left = y[left_mask]
                y_right = y[right_mask]

                loss = (
                    (len(y_left) / n_samples) * np.var(y_left)
                    + (len(y_right) / n_samples) * np.var(y_right)
                )

                if loss < best_loss:
                    best_loss = loss
                    best_feature = feature
                    best_thresh = thresh

        if best_feature is None:
            return TreeNode(value=np.mean(y))

        left_mask = X[:, best_feature] <= best_thresh
        right_mask = ~left_mask

        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return TreeNode(best_feature, best_thresh, left_child, right_child)

    def predict(self, X):
        return np.array([self._predict_row(x, self.root) for x in X])

    def _predict_row(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_row(x, node.left)
        else:
            return self._predict_row(x, node.right)

# ===================== TRAIN ONE TREE (PARALLEL UNIT) =====================
def train_single_tree(X, y, max_depth, min_samples_split):
    n_samples, n_features = X.shape
    max_features = int(np.sqrt(n_features))

    idxs = np.random.choice(n_samples, n_samples, replace=True)
    X_sample = X[idxs]
    y_sample = y[idxs]

    tree = DecisionTreeRegressorScratch(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        max_features=max_features
    )
    tree.fit(X_sample, y_sample)
    return tree

# ===================== RANDOM FOREST =====================
class RandomForestRegressorScratch:
    def __init__(self, n_trees=100, max_depth=8, min_samples_split=20, n_jobs=-1):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_jobs = n_jobs
        self.trees = []

    def fit(self, X, y):

        self.trees = Parallel(n_jobs=self.n_jobs)(
            delayed(train_single_tree)(
                X, y, self.max_depth, self.min_samples_split
            )
            for _ in range(self.n_trees)
        )

    def predict(self, X):
        preds = Parallel(n_jobs=self.n_jobs)(
            delayed(tree.predict)(X) for tree in self.trees
        )
        return np.mean(preds, axis=0)

# ===================== TRAIN =====================
model = RandomForestRegressorScratch(
    n_trees=300,
    max_depth=15,
    min_samples_split=10,
    n_jobs=-1   # use ALL CPU CORES
)

model.fit(X_train, y_train)

train_r2 = r2_score(y_train, model.predict(X_train))
test_r2 = r2_score(y_test, model.predict(X_test))
test_mae = mean_absolute_error(y_test, model.predict(X_test))

joblib.dump(model, "Bike_Sharing_Demand/saved_models/random_forest_scratch.pkl")

metrics = pd.DataFrame([{
    "Model": "random forest (scratch)",
    "Train_R2": train_r2,
    "Test_R2": test_r2,
    "Test_MAE": test_mae
}])

metrics.to_csv(
    "Bike_Sharing_Demand/results/random_forest_scratch_metrics.csv",
    index=False
)

