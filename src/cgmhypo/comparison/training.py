"""Training one BiLSTM and one random forest per target.

Each model writes `probabilities_dev.npy` and `probabilities_test.npy` to `<results>/<model>/<target>/`. A target
whose probabilities exist is skipped; delete its folder to retrain it (and delete `evaluation/` to rescore it).
"""
import time

import numpy as np
import pandas as pd
import torch

from .. import bilstm, forest
from ..features import DAVE_FEATURES
from .data import INPUT_LENGTH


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
            np.save(run_dir / f"probabilities_{split}.npy", bilstm.predict_proba(model, window_data, ids[split]).astype(np.float32))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return histories


def fit_forests(data, results_dir, targets, parameters=forest.RF_PARAMETERS):
    """Fit one forest per target on the training participants and save probabilities and feature importances."""
    importances = {}
    train_rows = data.rows("train")
    for target in targets:
        run_dir = results_dir / "random_forest" / target
        run_dir.mkdir(parents=True, exist_ok=True)
        importance_path = run_dir / "feature_importance.csv"
        if _has_probabilities(run_dir) and importance_path.exists():
            importances[target] = pd.read_csv(importance_path, index_col=0)["importance"]
            continue
        started = time.time()
        probabilities, importance = forest.fit_and_predict(
            data.features.iloc[train_rows].to_numpy(), data.labels(target)[train_rows] >= 1,
            {split: data.features.iloc[data.rows(split)].to_numpy() for split in ["dev", "test"]},
            parameters,
        )
        for split, values in probabilities.items():
            np.save(run_dir / f"probabilities_{split}.npy", values)
        importances[target] = importance.set_axis(DAVE_FEATURES)
        importances[target].to_csv(importance_path)
        print(f"random forest {target}: {time.time() - started:.0f} s", flush=True)
    table = pd.DataFrame(importances).loc[DAVE_FEATURES]
    return table.loc[table.mean(axis=1).sort_values(ascending=False).index]
