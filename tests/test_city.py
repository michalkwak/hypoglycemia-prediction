"""Cleaning helpers that do not need the CITY tables."""
import numpy as np
import pandas as pd

from cgmhypo.city import hba1c_at, keep_first_copies, to_minutes


def test_keep_first_copies_drops_readings_within_4_minutes_of_the_last_kept():
    minutes = np.array([0, 1, 5, 8, 9.5, 13.4, 14])
    np.testing.assert_array_equal(keep_first_copies(minutes), [True, False, True, False, True, False, True])


def test_hba1c_at_uses_the_most_recent_past_test():
    tests = pd.DataFrame({
        "PtID": [1, 1, 2],
        "time": pd.to_datetime(["2026-01-10", "2026-04-10", "2026-02-01"]),
        "value": [8.0, 7.0, 9.0],
    })
    sample_times = pd.to_datetime(["2026-01-01", "2026-01-10", "2026-04-09", "2026-04-10", "2026-06-01", "2026-03-01"])
    patients = np.array([1, 1, 1, 1, 1, 2])
    values = hba1c_at(patients, to_minutes(sample_times), tests)
    # Before the first test: the first test. Never a test from the future otherwise.
    np.testing.assert_array_equal(values, [8.0, 8.0, 8.0, 7.0, 7.0, 9.0])
