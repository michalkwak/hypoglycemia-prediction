"""Tabular learners: random forest (Dave et al., 2021), XGBoost (Duckworth et al., 2024) and logistic regression.

All settings are fixed in advance and are the same for every feature set and target; nothing is tuned on test
results.

- **Random forest.** Dave et al. used R's randomForest without reporting its settings. scikit-learn grows 300 trees
  with floor(sqrt(p)) candidate features per split (R's default; 3 for Dave et al.'s nine features). Each tree is
  fitted to 500,000 bootstrap rows with at least 20 rows per leaf, which keeps the forest within memory. Adjacent
  5-min rows are near duplicates, so little information is lost.
- **XGBoost.** Duckworth et al. tuned their hyperparameters with Optuna and report them only in a supplement. Here
  common defaults are used: depth 6, learning rate 0.05, 80 % row and column subsampling, histogram trees, and up to
  2,000 rounds with early stopping after 50 rounds without a lower development-set log loss. The development set is
  used for early stopping, as it is for the BiLSTM.
- **Logistic regression.** Standardised inputs, L2 penalty with C = 1, no class weights (so probabilities stay
  calibrated). It is the linear reference both Dave et al. and Duckworth et al. reported.
"""
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import settings

RF_PARAMETERS = {
    "n_estimators": 300, "min_samples_leaf": 20, "max_samples": 500_000,
    "bootstrap": True, "n_jobs": -1,
}
XGB_PARAMETERS = {
    "n_estimators": 2000, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8,
    "tree_method": "hist", "early_stopping_rounds": 50, "eval_metric": "logloss", "n_jobs": -1,
}
LOGISTIC_PARAMETERS = {"C": 1.0, "max_iter": 1000}
SMOKE_PARAMETERS = {
    "random_forest": {**RF_PARAMETERS, "n_estimators": 20, "max_samples": 50_000},
    "xgboost": {**XGB_PARAMETERS, "n_estimators": 50},
    "logistic": {**LOGISTIC_PARAMETERS, "max_iter": 100},
}
PARAMETERS = {"random_forest": RF_PARAMETERS, "xgboost": XGB_PARAMETERS, "logistic": LOGISTIC_PARAMETERS}


def fit_and_predict(family, X_train, y_train, X_dev, y_dev, X_predict, parameters=None, use_gpu=False):
    """Fit one model and return P(positive) for each array in `X_predict` (a dict) and its feature importances.

    Forests take several GB, so models are not returned. Importances are impurity decrease (forest), gain (XGBoost)
    or absolute standardised coefficients (logistic regression).
    """
    model, importance, details = fit(family, X_train, y_train, X_dev, y_dev, parameters, use_gpu)
    probabilities = {name: predict(model, X) for name, X in X_predict.items()}
    return probabilities, importance, details


def predict(model, X):
    """P(positive) as float32."""
    return model.predict_proba(X)[:, 1].astype(np.float32)


def fit(family, X_train, y_train, X_dev, y_dev, parameters=None, use_gpu=False):
    """Fit one model; return it, its feature importances and fit details (see fit_and_predict)."""
    parameters = dict(parameters or PARAMETERS[family])
    if family in ("random_forest", "xgboost"):
        parameters["random_state"] = settings.SEED
    if family == "random_forest":
        parameters["max_samples"] = min(parameters["max_samples"], len(y_train))
        model = RandomForestClassifier(max_features=math.isqrt(X_train.shape[1]), **parameters)
        model.fit(X_train, y_train)
        importance = model.feature_importances_
    elif family == "xgboost":
        from xgboost import XGBClassifier
        model = XGBClassifier(device="cuda" if use_gpu else "cpu", **parameters)
        model.fit(X_train, y_train, eval_set=[(X_dev, y_dev)], verbose=False)
        model.set_params(device="cpu")   # predict on the CPU, where the data are
        importance = model.feature_importances_
    elif family == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(**parameters))
        model.fit(X_train, y_train)
        importance = np.abs(model[-1].coef_[0])
    else:
        raise ValueError(family)
    details = {"best_iteration": int(model.best_iteration)} if family == "xgboost" else {}
    return model, pd.Series(importance, name="importance"), details
