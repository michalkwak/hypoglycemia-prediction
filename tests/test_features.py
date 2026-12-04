"""Dave et al. features: hand-checked values, no look-ahead, chunking."""
import numpy as np
import pytest

from cgmhypo import features
from cgmhypo.features import DAVE_FEATURES, dave_features, recent_slope
from conftest import regular_readings


def test_rising_ramp():
    readings = regular_readings(100 + 2 * np.arange(48))
    row = dave_features(readings, np.array([47])).iloc[0]
    assert list(dave_features(readings, np.array([47])).columns) == DAVE_FEATURES
    assert row["glucose"] == 194
    assert row["diff_10"] == 4
    assert row["sd_2hr"] == pytest.approx(2 * np.std(np.arange(24), ddof=1), rel=1e-6)
    assert row["sd_4hr"] == pytest.approx(2 * np.std(np.arange(48), ddof=1), rel=1e-6)
    assert row["pos"] == 46        # 23 steps of +2 in the last 2 h
    assert row["max_pos"] == 2
    assert row["max_neg"] == 0
    assert row["hour"] == 3        # 47 * 5 min = 03:55
    assert row["day"] == 0         # Monday


def test_falling_ramp():
    readings = regular_readings(300 - 3 * np.arange(48))
    row = dave_features(readings, np.array([47])).iloc[0]
    assert row["diff_10"] == -6
    assert row["pos"] == 0
    assert row["max_pos"] == 0
    assert row["max_neg"] == -3


def test_features_use_exactly_the_last_four_hours(rng):
    glucose = 120 + rng.normal(0, 20, 200)
    end = 120
    baseline = dave_features(regular_readings(glucose), np.array([end]))

    future = glucose.copy()
    future[end + 1:] += rng.normal(0, 50, len(future) - end - 1)
    assert dave_features(regular_readings(future), np.array([end])).equals(baseline), "features look ahead"

    before_window = glucose.copy()
    before_window[:end - 47] = 400
    assert dave_features(regular_readings(before_window), np.array([end])).equals(baseline)

    first_in_window = glucose.copy()
    first_in_window[end - 47] += 30
    changed = dave_features(regular_readings(first_in_window), np.array([end]))
    assert changed["sd_4hr"].iloc[0] != baseline["sd_4hr"].iloc[0]


def test_chunking_does_not_change_features(random_readings, monkeypatch):
    ends = random_readings.prediction_ends(48, 0)
    whole = dave_features(random_readings, ends)
    monkeypatch.setattr(features, "CHUNK_SIZE", 37)
    assert dave_features(random_readings, ends).equals(whole)


def test_recent_slope():
    readings = regular_readings(100 + 2 * np.arange(10))
    np.testing.assert_allclose(recent_slope(readings, np.array([5, 9])), [0.4, 0.4])
    flat_then_step = regular_readings([100, 100, 100, 100, 100, 130])
    assert recent_slope(flat_then_step, np.array([4]))[0] == pytest.approx(0)   # ignores the later reading
