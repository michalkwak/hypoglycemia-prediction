"""Segments, prediction times, labels, participant split and episodes."""
import numpy as np
import pytest

from cgmhypo.series import episode_onsets, hypo_class, split_participants
from conftest import make_readings, regular_readings


def segment_ids(readings):
    return np.cumsum(readings.position == 0) - 1


def test_segments_break_at_gaps_and_participants():
    # Participant 1: three readings, a 10-min gap, two readings. Participant 2 continues 5 min later.
    readings = make_readings([1, 1, 1, 1, 1, 2, 2], [0, 5, 10, 20, 25, 30, 35], [100] * 7)
    np.testing.assert_array_equal(readings.position, [0, 1, 2, 0, 1, 0, 1])
    np.testing.assert_array_equal(readings.remaining, [2, 1, 0, 1, 0, 1, 0])
    np.testing.assert_array_equal(readings.segment_length, [3, 3, 3, 2, 2, 2, 2])


def test_jitter_up_to_7_5_minutes_keeps_the_segment():
    readings = make_readings([1, 1, 1, 1], [0, 5.4, 12.9, 20.5], [100] * 4)
    np.testing.assert_array_equal(readings.position, [0, 1, 2, 0])   # 7.5 is allowed, 7.6 is a gap


def test_prediction_ends_on_a_small_example():
    readings = make_readings([1, 1, 1, 1, 1, 2, 2], [0, 5, 10, 20, 25, 30, 35], [100] * 7)
    np.testing.assert_array_equal(readings.prediction_ends(history=2, future=1), [1])
    np.testing.assert_array_equal(readings.prediction_ends(history=1, future=0), np.arange(7))
    np.testing.assert_array_equal(readings.prediction_ends(history=3, future=0), [2])


@pytest.mark.parametrize("history, future", [(1, 1), (6, 6), (48, 6), (72, 12)])
def test_windows_never_cross_a_segment(random_readings, history, future):
    readings = random_readings
    ends = readings.prediction_ends(history, future)
    assert len(ends) > 0
    segment = segment_ids(readings)
    for offset in (-(history - 1), future):
        np.testing.assert_array_equal(segment[ends + offset], segment[ends])
    # and every reading that could be a prediction time is one
    expected = [i for i in range(len(readings))
                if i - (history - 1) >= 0 and i + future < len(readings)
                and segment[i - (history - 1)] == segment[i] == segment[i + future]]
    np.testing.assert_array_equal(ends, expected)


def test_window_gathers_by_offset():
    readings = regular_readings(np.arange(10) * 10.0)
    np.testing.assert_array_equal(readings.window([3, 7], [-2, 0, 1]), [[10, 30, 40], [50, 70, 80]])


def test_hypo_class_thresholds():
    values = np.array([80, 70, 69.9, 54, 53.9, 39])
    np.testing.assert_array_equal(hypo_class(values), [0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(hypo_class(values, mild_includes_70=True), [0, 1, 1, 1, 2, 2])


def test_split_participants_is_a_partition():
    ids = np.arange(1000, 1153)   # CITY size
    split = split_participants(ids, seed=7)
    assert sorted(split.index) == sorted(ids)
    assert split.index.is_unique
    counts = split.value_counts()
    assert counts["train"] == round(0.70 * 153)
    assert counts["dev"] == round(0.15 * 153)
    assert counts.sum() == 153


def test_split_participants_is_reproducible():
    ids = np.arange(100)
    first, again = split_participants(ids, seed=7), split_participants(ids, seed=7)
    assert first.sort_index().equals(again.sort_index())
    assert not first.sort_index().equals(split_participants(ids, seed=8).sort_index())


def test_split_participants_ignores_input_order():
    ids = np.arange(100)
    assert split_participants(ids, seed=3).sort_index().equals(split_participants(ids, seed=3).sort_index())


def episode_series():
    glucose = np.full(30, 100.0)
    glucose[[3, 10, 11, 14, 25]] = 60   # 3: too early in the segment; 14: within 30 min of 11; 25: a new episode
    return regular_readings(glucose)


def test_episode_onsets_merge_dips_within_30_minutes():
    readings = episode_series()
    np.testing.assert_array_equal(episode_onsets(readings, np.arange(30)), [10, 25])


def test_episode_onsets_need_lead_prediction_times():
    readings = episode_series()
    ends = np.setdiff1d(np.arange(30), [22])   # one missing prediction time in the 30 min before onset 25
    np.testing.assert_array_equal(episode_onsets(readings, ends), [10])


def test_episode_onsets_reset_at_a_new_segment():
    # A low reading at the start of a new segment is not an onset: its 30 min of history is unknown.
    minutes = np.r_[5 * np.arange(10), 100 + 5 * np.arange(10)]
    glucose = np.full(20, 100.0)
    glucose[[10, 18]] = 60
    readings = make_readings(np.ones(20), minutes, glucose)
    np.testing.assert_array_equal(episode_onsets(readings, np.arange(20)), [18])
