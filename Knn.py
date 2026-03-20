# knn_from_scratch.py

import numpy as np
from collections import Counter


# -----------------------------
# Distance Function
# -----------------------------
def euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2) ** 2))


# -----------------------------
# KNN Class
# -----------------------------
class KNN:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predictions = [self._predict(x) for x in X]
        return np.array(predictions)

    def _predict(self, x):
        # Step 1: Compute distances
        distances = [euclidean_distance(x, x_train) for x_train in self.X_train]

        # Step 2: Get k nearest neighbors
        k_indices = np.argsort(distances)[:self.k]

        # Step 3: Get labels of nearest neighbors
        k_nearest_labels = [self.y_train[i] for i in k_indices]

        # Step 4: Majority vote
        most_common = Counter(k_nearest_labels).most_common(1)

        return most_common[0][0]
# -----------------------------
# Main Function (Testing)
# -----------------------------
if __name__ == "__main__":
    # Dataset
    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [6, 7],
        [7, 8],
        [8, 9]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    # Model
    model = KNN(k=3)
    model.fit(X, y)

    # Test Data
    X_test = np.array([[5, 5]])

    # Prediction
    predictions = model.predict(X_test)

    print("Prediction:", predictions)