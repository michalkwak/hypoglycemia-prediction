"""BiLSTM data handling: standardisation from training participants only, window gathering, model shape."""
import numpy as np
import pandas as pd
import pytest
import torch

from cgmhypo.bilstm import CONTEXT_COLUMNS, HIDDEN_UNITS, ShaoBiLSTM, WindowData, predict_proba
from conftest import make_readings

HISTORY = 6


def two_participants(rng, test_glucose_shift=0.0):
    n = 40
    glucose = np.r_[100 + rng.normal(0, 10, n), 250 + test_glucose_shift + rng.normal(0, 10, n)]
    readings = make_readings(np.repeat([1, 2], n), np.tile(5 * np.arange(n), 2), glucose)
    ends = readings.prediction_ends(HISTORY, 0)
    samples = pd.DataFrame({
        "PtID": readings.patient[ends],
        "female": (readings.patient[ends] == 2).astype(float),
        "age": np.where(readings.patient[ends] == 1, 15.0, 22.0) + rng.normal(0, 0.1, len(ends)),
        "hba1c": np.where(readings.patient[ends] == 1, 8.0, 9.5) + rng.normal(0, 0.1, len(ends)),
    })
    train_mask = samples["PtID"].to_numpy() == 1
    return readings, ends, samples, train_mask


def window_data(rng, test_glucose_shift=0.0):
    readings, ends, samples, train_mask = two_participants(rng, test_glucose_shift)
    data = WindowData(readings, ends, samples, train_mask, [1], HISTORY, torch.device("cpu"))
    return data, readings, ends, samples, train_mask


def test_standardisation_uses_training_participants_only():
    data, readings, *_ = window_data(np.random.default_rng(0))
    train = readings.patient == 1
    assert data.glucose_mean == pytest.approx(readings.glucose[train].mean())
    assert data.glucose_sd == pytest.approx(readings.glucose[train].std())

    shifted, *_ = window_data(np.random.default_rng(0), test_glucose_shift=100.0)
    assert shifted.glucose_mean == pytest.approx(data.glucose_mean)   # test participants do not leak in


def test_context_standardised_with_training_samples():
    data, _, _, samples, train_mask = window_data(np.random.default_rng(0))
    context = data.context.numpy()
    for column in ["age", "hba1c"]:
        values = context[train_mask, CONTEXT_COLUMNS.index(column)]
        assert values.mean() == pytest.approx(0, abs=1e-5)
        assert values.std(ddof=1) == pytest.approx(1, abs=1e-4)
    np.testing.assert_array_equal(context[:, CONTEXT_COLUMNS.index("female")], samples["female"])


def test_batch_gathers_the_right_windows():
    data, readings, ends, *_ = window_data(np.random.default_rng(0))
    ids = data.ids([0, 5, len(ends) - 1])
    windows, context = data.batch(ids)
    assert windows.shape == (3, HISTORY, 1)
    assert context.shape == (3, len(CONTEXT_COLUMNS))
    expected = (readings.window(ends[[0, 5, len(ends) - 1]], np.arange(-(HISTORY - 1), 1)) - data.glucose_mean) / data.glucose_sd
    np.testing.assert_allclose(windows.squeeze(-1).numpy(), expected, rtol=1e-5)


def test_model_output_and_initialisation():
    torch.manual_seed(0)
    model = ShaoBiLSTM()
    logits = model(torch.randn(4, 72, 1), torch.randn(4, len(CONTEXT_COLUMNS)))
    assert logits.shape == (4, 3)
    forget = slice(HIDDEN_UNITS, 2 * HIDDEN_UNITS)
    for direction in ["", "_reverse"]:
        assert (getattr(model.lstm, f"bias_ih_l0{direction}")[forget] == 1).all()
        assert (getattr(model.lstm, f"bias_hh_l0{direction}") == 0).all()


def test_predict_proba_rows_sum_to_one():
    data, _, ends, *_ = window_data(np.random.default_rng(0))
    torch.manual_seed(0)
    proba = predict_proba(ShaoBiLSTM(), data, data.ids(np.arange(len(ends))))
    assert proba.shape == (len(ends), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1, rtol=1e-5)
