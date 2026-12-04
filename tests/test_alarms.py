"""Alarm replay: consecutive readings, snooze, detection window and lead time."""
import numpy as np
import pandas as pd
import pytest

from cgmhypo.alarms import (
    ALARM_RULES, alarm_bootstrap, alarm_events, alarm_outcomes, alarm_setup, choose_alarm_threshold,
    consecutive_counts, fire_alarms,
)


def test_consecutive_counts_restart_at_new_runs():
    condition = np.array([True, True, False, True, True, True])
    run_start = np.array([True, False, False, False, True, False])
    np.testing.assert_array_equal(consecutive_counts(condition, run_start), [1, 2, 0, 1, 1, 2])


def simple_setup(n=10, codes=None, glucose=None, minutes=None):
    return {
        "eligible": (np.full(n, 100.0) if glucose is None else np.asarray(glucose)) >= 70,
        "run_start": np.r_[True, np.zeros(n - 1, bool)],
        "minutes": 5.0 * np.arange(n) if minutes is None else np.asarray(minutes, float),
        "codes": np.zeros(n, int) if codes is None else np.asarray(codes),
    }


def test_every_reading_fires_on_every_row_above_threshold():
    score = np.array([0.1, 0.9, 0.9, 0.2, 0.9])
    np.testing.assert_array_equal(fire_alarms(score, 0.5, simple_setup(5), 1, 0), [1, 2, 4])


def test_consecutive_rule():
    score = np.array([0.1, 0.9, 0.9, 0.2, 0.9, 0.9, 0.9])
    np.testing.assert_array_equal(fire_alarms(score, 0.5, simple_setup(7), 2, 0), [2, 5, 6])
    np.testing.assert_array_equal(fire_alarms(score, 0.5, simple_setup(7), 3, 0), [6])


def test_snooze_30_minutes():
    np.testing.assert_array_equal(fire_alarms(np.ones(10), 0.5, simple_setup(10), 1, 30), [0, 6])


def test_snooze_tolerates_clock_jitter():
    minutes = [0, 5, 10, 15, 20, 25, 29]   # 29 min is within the 2.5-min tolerance
    np.testing.assert_array_equal(fire_alarms(np.ones(7), 0.5, simple_setup(7, minutes=minutes), 1, 30), [0, 6])


def test_snooze_resets_for_a_new_participant():
    codes = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    np.testing.assert_array_equal(fire_alarms(np.ones(10), 0.5, simple_setup(10, codes=codes), 1, 30), [0, 3, 9])


def test_no_alarm_while_already_low():
    glucose = [100, 65, 100]
    np.testing.assert_array_equal(fire_alarms(np.ones(3), 0.5, simple_setup(3, glucose=glucose), 1, 0), [0, 2])


def test_detection_window_and_lead_time():
    setup = {
        "ends": np.arange(50),
        "all_minutes": 5.0 * np.arange(50),
        "onsets": np.array([20, 30, 45]),
        "true_alarm": np.zeros(50, bool),
    }
    # Onset 20: alarms at 13 (35 min ahead, too early) and 15 (25 min ahead).
    # Onset 30: alarm at the onset itself is not ahead of it.
    # Onset 45: alarm exactly 30 min ahead counts.
    fired = np.array([13, 15, 30, 39])
    detected, lead, _ = alarm_events(fired, setup)
    np.testing.assert_array_equal(detected, [True, False, True])
    np.testing.assert_array_equal(lead, [25, np.nan, 30])


def test_no_alarms_detects_nothing():
    setup = {"ends": np.arange(10), "all_minutes": 5.0 * np.arange(10), "onsets": np.array([8]),
             "true_alarm": np.zeros(10, bool)}
    detected, lead, true_alarms = alarm_events(np.array([], int), setup)
    assert not detected.any() and np.isnan(lead).all() and len(true_alarms) == 0


def two_participant_setup():
    """Two participants, 288 prediction times each (one day), one episode each."""
    n = 288
    glucose = np.full(2 * n, 120.0)
    onsets = np.array([100, n + 200])
    for onset in onsets:
        glucose[onset - 6:onset] = np.linspace(110, 75, 6)
        glucose[onset:onset + 4] = 60
    table = pd.DataFrame({
        "PtID": np.repeat([7, 9], n), "end_index": np.arange(2 * n), "glucose": glucose,
        "min_next_30": [glucose[i + 1:i + 7].min() if i + 1 < 2 * n else np.inf for i in range(2 * n)],
        "low_30_60": np.zeros(2 * n, bool),
    })
    true_alarm = table["min_next_30"].to_numpy() < 70
    setup = alarm_setup(table, 5.0 * np.arange(2 * n), onsets, np.array([7, 9]), true_alarm)
    score = -glucose   # a perfect-ish risk score: lower glucose, higher risk
    return setup, score


def test_alarm_outcomes_on_a_toy_day():
    setup, score = two_participant_setup()
    fired = fire_alarms(score, -90, setup, **ALARM_RULES["snooze_30"])
    outcomes = alarm_outcomes(fired, setup)
    assert outcomes["episodes"] == 2
    assert outcomes["episode_sensitivity"] == 1
    assert outcomes["alarms_per_day"] == pytest.approx(len(fired) / 2)
    assert outcomes["alarm_precision"] == 1


def test_alarm_bootstrap_weights_whole_participants():
    setup, score = two_participant_setup()
    fired = fire_alarms(score, -90, setup, **ALARM_RULES["snooze_30"])
    resamples = alarm_bootstrap(fired, setup, n_resamples=20, seed=3)
    assert len(resamples) == 20
    assert (resamples["episode_sensitivity"] == 1).all()
    np.testing.assert_allclose(resamples["alarms_per_day"], len(fired) / 2)   # both participants alike


def test_choose_alarm_threshold_reaches_the_target():
    setup, score = two_participant_setup()
    rule = ALARM_RULES["every_reading"]
    threshold, reached = choose_alarm_threshold(score, setup, rule, target_sensitivity=1.0)
    assert reached
    assert alarm_outcomes(fire_alarms(score, threshold, setup, **rule), setup)["episode_sensitivity"] == 1
    higher = np.unique(score[setup["eligible"]])
    higher = higher[higher > threshold]
    if len(higher):
        assert alarm_outcomes(fire_alarms(score, higher[0], setup, **rule), setup)["episode_sensitivity"] < 1
