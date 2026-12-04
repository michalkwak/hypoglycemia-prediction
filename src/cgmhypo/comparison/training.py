"""Training one model per target.

Each model writes `probabilities_dev.npy` and `probabilities_test.npy` to `<results>/<model>/<target>/`. A target
whose probabilities exist is skipped; delete its folder to retrain it (and delete `evaluation/` to rescore it).
"""
import time

import numpy as np
import pandas as pd
import torch

from .. import bilstm, tabular
from ..atomic import atomic_path
from .data import INPUT_LENGTH
from .models import MODELS, feature_matrix, feature_names


def _has_probabilities(run_dir):
    return all((run_dir / f"probabilities_{split}.npy").exists() for split in ["dev", "test"])


def train_bilstms(data, results_dir, targets, config=bilstm.STABILISED, device=None, progress_every=10_000):
    """Train (or load) one BiLSTM per target and save its development and test probabilities."""
    histories, window_data = {}, None
    for target in targets:
        run_dir = results_dir / "bilstm" / target
        if _has_probabilities(run_dir):
            histories[target] = pd.read_csv(run_dir / "history.csv")
            continue
        if window_data is None:
            device = device or bilstm.default_device()
            train_mask = data.samples["split"] == "train"
            train_patients = data.participants.loc[data.participants["split"] == "train", "PtID"]
            window_data = bilstm.WindowData(data.readings, data.samples["end_index"].to_numpy(), data.samples, train_mask,
                                            train_patients, INPUT_LENGTH, device)
            ids = {split: window_data.ids(data.rows(split)) for split in ["train", "dev", "test"]}
        labels = window_data.labels(data.labels(target))
        model, histories[target] = bilstm.train(run_dir, window_data, labels, ids["train"], ids["dev"], config,
                                                name=f"bilstm {target}", progress_every=progress_every)
        for split in ["dev", "test"]:
            with atomic_path(run_dir / f"probabilities_{split}.npy") as partial:
                np.save(partial, bilstm.predict_proba(model, window_data, ids[split]).astype(np.float32))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return histories


class FeatureCache:
    """Builds each representation's train, dev and test matrices once and keeps the most recent one in memory."""

    def __init__(self, data):
        self.data, self.features, self.matrices = data, None, None

    def get(self, features):
        if features != self.features:
            self.matrices = None   # free the previous representation first
            self.matrices = {split: feature_matrix(self.data, features, self.data.rows(split)) for split in ["train", "dev", "test"]}
            self.features = features
        return self.matrices


def fit_tabular(data, results_dir, model_name, targets, parameters=None, cache=None):
    """Fit one tabular model per target on the training participants; save probabilities, importances and details."""
    model = MODELS[model_name]
    cache = cache or FeatureCache(data)
    train_rows, dev_rows = data.rows("train"), data.rows("dev")
    for target in targets:
        run_dir = results_dir / model_name / target
        run_dir.mkdir(parents=True, exist_ok=True)
        if _has_probabilities(run_dir) and (run_dir / "feature_importance.csv").exists():
            continue
        started = time.time()
        X = cache.get(model.features)
        y = data.labels(target) >= 1
        probabilities, importance, details = tabular.fit_and_predict(
            model.family, X["train"], y[train_rows], X["dev"], y[dev_rows], {split: X[split] for split in ["dev", "test"]},
            parameters, use_gpu=torch.cuda.is_available(),
        )
        for split, values in probabilities.items():
            with atomic_path(run_dir / f"probabilities_{split}.npy") as partial:
                np.save(partial, values)
        with atomic_path(run_dir / "fit.csv") as partial:
            pd.Series({**details, "seconds": time.time() - started}).to_csv(partial, header=["value"])
        with atomic_path(run_dir / "feature_importance.csv") as partial:   # last: marks the model finished
            importance.set_axis(feature_names(model.features)).to_csv(partial)
        print(f"{model_name} {target}: {time.time() - started:.0f} s", flush=True)
    return cache


def importance_table(results_dir, model_name, targets):
    """Feature importances per target (columns), sorted by their mean."""
    importances = {target: pd.read_csv(results_dir / model_name / target / "feature_importance.csv", index_col=0)["importance"]
                   for target in targets if (results_dir / model_name / target / "feature_importance.csv").exists()}
    table = pd.DataFrame(importances)
    return table.loc[table.mean(axis=1).sort_values(ascending=False).index]
