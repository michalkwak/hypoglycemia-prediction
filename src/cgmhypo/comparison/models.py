"""The compared models: a grid of input representation x model family, plus two references.

Input representations (all end at the prediction time t):
- `dave`: Dave et al.'s nine VIP-selected features (4 h of CGM, hour and day of week).
- `dave_context`: the same plus sex, age and HbA1c, the BiLSTM's context factors.
- `raw_context`: the 72 raw readings of the last 6 h plus sex, age and HbA1c. This is exactly the BiLSTM's input,
  and it is how Shao et al. fed their random forest and SVM.

Model families: logistic regression, random forest, XGBoost (cgmhypo.tabular) and the BiLSTM (cgmhypo.bilstm),
which only takes `raw_context`.

References, which need no training:
- `last_reading`: the negated current reading, so a lower glucose means a higher risk.
- `slope_extrapolation`: glucose extrapolated along its current rate of change, which is how device "low soon"
  alerts work. The rate is the least-squares slope of the last four readings (15 min). For a target window from
  a to b minutes ahead, the score is the negated lower of the two extrapolated values at a and b min.
"""
from dataclasses import dataclass

import numpy as np

from ..bilstm import CONTEXT_COLUMNS
from ..features import DAVE_FEATURES
from .data import INPUT_LENGTH

FEATURE_SETS = {
    "dave": "Dave features",
    "dave_context": "Dave features + context",
    "raw_context": "Raw 6 h + context",
}


@dataclass(frozen=True)
class Model:
    name: str
    label: str
    family: str             # bilstm, random_forest, xgboost, logistic or reference
    features: str | None    # a FEATURE_SETS key; None for the references
    probabilistic: bool = True


def _grid_model(family, family_label, features):
    suffix = {"dave": "", "dave_context": "_context", "raw_context": "_raw"}[features]
    return Model(f"{family}{suffix}", f"{family_label}, {FEATURE_SETS[features]}", family, features)


MODEL_LIST = [
    Model("bilstm", "BiLSTM (Shao)", "bilstm", "raw_context"),
    Model("random_forest", "Random forest (Dave)", "random_forest", "dave"),
    _grid_model("random_forest", "Random forest", "dave_context"),
    _grid_model("random_forest", "Random forest", "raw_context"),
    *[_grid_model("xgboost", "XGBoost", features) for features in FEATURE_SETS],
    *[_grid_model("logistic", "Logistic regression", features) for features in FEATURE_SETS],
    Model("slope_extrapolation", "Slope extrapolation", "reference", None, probabilistic=False),
    Model("last_reading", "Last reading", "reference", None, probabilistic=False),
]
MODELS = {model.name: model for model in MODEL_LIST}
CORE_MODELS = ["bilstm", "random_forest", "last_reading"]   # the thesis's original comparison
TABULAR_MODELS = [m.name for m in MODEL_LIST if m.family in ("random_forest", "xgboost", "logistic")]
FAMILY_LABELS = {"logistic": "Logistic regression", "random_forest": "Random forest", "xgboost": "XGBoost", "bilstm": "BiLSTM"}


def feature_names(features):
    if features == "dave":
        return list(DAVE_FEATURES)
    if features == "dave_context":
        return [*DAVE_FEATURES, *CONTEXT_COLUMNS]
    return [f"glucose_t{-5 * (INPUT_LENGTH - 1 - i)}" for i in range(INPUT_LENGTH)] + CONTEXT_COLUMNS


def feature_matrix(data, features, rows):
    """Inputs of one representation for the given sample rows, as a float32 array."""
    context = data.samples[CONTEXT_COLUMNS].to_numpy(np.float32)[rows]
    if features == "dave":
        return data.features.to_numpy(np.float32)[rows]
    if features == "dave_context":
        return np.hstack([data.features.to_numpy(np.float32)[rows], context])
    ends = data.samples["end_index"].to_numpy()[rows]
    return np.hstack([data.readings.window(ends, np.arange(-(INPUT_LENGTH - 1), 1)).astype(np.float32), context])

