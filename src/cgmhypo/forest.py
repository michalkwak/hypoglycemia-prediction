"""Random forest of Dave et al. (2021) on their nine VIP-selected features.

Dave et al. used R's randomForest and did not report its settings. scikit-learn grows 300 trees with 3 candidate
features per split, which is R's default sqrt(9). Each tree is fitted to 500,000 bootstrap rows with at least 20 rows
per leaf. Leaf size and row sampling keep the forest within memory; adjacent 5-min rows are near duplicates, so little
information is lost.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

SEED = 42
RF_PARAMETERS = {
    "n_estimators": 300, "max_features": 3, "min_samples_leaf": 20, "max_samples": 500_000,
    "bootstrap": True, "n_jobs": -1, "random_state": SEED,
}
SMOKE_RF_PARAMETERS = {**RF_PARAMETERS, "n_estimators": 20, "max_samples": 50_000}


def fit_and_predict(X_train, y_train, X_predict, parameters=RF_PARAMETERS):
    """Fit one forest and return P(positive) for each array in `X_predict` (a dict) and the impurity importances.

    Forests take several GB, so they are not returned.
    """
    parameters = {**parameters, "max_samples": min(parameters["max_samples"], len(y_train))}
    forest = RandomForestClassifier(**parameters)
    forest.fit(X_train, y_train)
    probabilities = {name: forest.predict_proba(X)[:, 1].astype(np.float32) for name, X in X_predict.items()}
    importances = pd.Series(forest.feature_importances_, name="importance")
    return probabilities, importances
