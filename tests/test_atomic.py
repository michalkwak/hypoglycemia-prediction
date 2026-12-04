"""Atomic saves, and BiLSTM training that resumes from its checkpoint."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from cgmhypo import bilstm
from cgmhypo.atomic import atomic_path
from test_bilstm import HISTORY, two_participants


def test_completed_write_replaces_the_file(tmp_path):
    target = tmp_path / "probabilities_test.npy"
    with atomic_path(target) as partial:
        np.save(partial, np.arange(5))
    np.testing.assert_array_equal(np.load(target), np.arange(5))
    assert [p.name for p in tmp_path.iterdir()] == ["probabilities_test.npy"]   # no ".npy.npy", no leftovers


def test_interrupted_write_leaves_the_old_file(tmp_path):
    target = tmp_path / "results.csv"
    target.write_text("old\n")
    with pytest.raises(KeyboardInterrupt):
        with atomic_path(target) as partial:
            partial.write_text("half")
            raise KeyboardInterrupt
    assert target.read_text() == "old\n"
    assert [p.name for p in tmp_path.iterdir()] == ["results.csv"]


def test_interrupted_first_write_leaves_no_file(tmp_path):
    target = tmp_path / "checkpoint.pt"
    with pytest.raises(KeyboardInterrupt):
        with atomic_path(target) as partial:
            torch.save({"a": 1}, partial)
            raise KeyboardInterrupt
    assert not any(tmp_path.iterdir())


def tiny_training(tmp_path, max_epochs):
    readings, ends, samples, train_mask = two_participants(np.random.default_rng(0))
    data = bilstm.WindowData(readings, ends, samples, train_mask, [1], HISTORY, torch.device("cpu"))
    labels = data.labels(np.arange(len(ends)) % 3)
    rows = np.arange(len(ends))
    config = replace(bilstm.STABILISED, max_epochs=max_epochs, patience=100, max_steps_per_epoch=2, seed=1)
    return bilstm.train(tmp_path, data, labels, data.ids(rows[train_mask]), data.ids(rows[~train_mask]), config,
                        progress_every=10**9)


def test_training_resumes_where_it_stopped(tmp_path, monkeypatch):
    straight_model, straight = tiny_training(tmp_path / "straight", max_epochs=3)

    # Ctrl+C during epoch 3: epochs 1 and 2 are checkpointed, nothing is finished.
    original = bilstm.train_one_epoch

    def interrupted(model, optimizer, data, labels, train_ids, epoch, *args):
        if epoch == 3:
            raise KeyboardInterrupt
        return original(model, optimizer, data, labels, train_ids, epoch, *args)

    run = tmp_path / "resumed"
    monkeypatch.setattr(bilstm, "train_one_epoch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tiny_training(run, max_epochs=3)
    monkeypatch.setattr(bilstm, "train_one_epoch", original)
    assert sorted(p.name for p in run.iterdir()) == ["checkpoint.pt", "config.csv"]

    resumed_model, resumed = tiny_training(run, max_epochs=3)
    assert sorted(p.name for p in run.iterdir()) == ["config.csv", "history.csv", "model.pt"]
    pd.testing.assert_series_equal(resumed["train_loss"], straight["train_loss"])
    for key, value in straight_model.state_dict().items():
        torch.testing.assert_close(resumed_model.state_dict()[key], value)
