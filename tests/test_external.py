"""Combining the development and external cohorts, and weekday averaging, on synthetic data."""
import numpy as np
import pandas as pd

from cgmhypo.bilstm import CONTEXT_COLUMNS
from cgmhypo.comparison import external
from cgmhypo.comparison.data import ComparisonData
from cgmhypo.features import DAVE_FEATURES
from conftest import make_readings


def cohort(patients, splits, n_per_patient=10, glucose=100.0):
    readings = make_readings(np.repeat(patients, n_per_patient), np.tile(5 * np.arange(n_per_patient), len(patients)),
                             np.full(n_per_patient * len(patients), glucose))
    ends = np.arange(len(readings))[readings.position >= 2]
    split_of = dict(zip(patients, splits))
    samples = pd.DataFrame({"PtID": readings.patient[ends], "end_index": ends, "glucose": readings.glucose[ends]})
    samples["split"] = samples["PtID"].map(split_of)
    for column in CONTEXT_COLUMNS:
        samples[column] = 1.0
    features = pd.DataFrame(np.ones((len(ends), len(DAVE_FEATURES)), dtype=np.float32), columns=DAVE_FEATURES)
    participants = pd.DataFrame({"PtID": patients, "split": splits, "female": 1.0, "age": 30.0, "baseline_hba1c": 7.0})
    episodes = pd.DataFrame({"reading_index": [ends[0]], "PtID": [patients[0]], "split": [splits[0]]})
    tests = pd.DataFrame({"PtID": patients, "time": pd.Timestamp("2026-01-01"), "value": 7.0})
    return ComparisonData(readings, participants, samples, features, episodes, tests, pd.Series({"kept": len(readings)}))


def test_combine_keeps_city_train_and_dev_and_makes_the_external_cohort_the_test_set():
    city = cohort([1, 2, 3], ["train", "dev", "test"], glucose=100.0)
    replace = cohort([1, 2], ["test", "test"], glucose=200.0)
    data = external.combine(city, replace)

    assert len(data.readings) == len(city.readings) + len(replace.readings)
    # CITY rows first and unchanged; CITY's own test participants are not used
    pd.testing.assert_frame_equal(data.samples.iloc[:len(city.samples)].drop(columns="split"), city.samples.drop(columns="split"))
    assert set(data.samples.loc[data.samples["PtID"] == 3, "split"]) == {external.DEVELOPMENT_TEST}
    # The external cohort is the test set, with IDs that cannot collide and end indices into the combined readings
    test = data.samples.iloc[data.rows("test")]
    assert set(test["PtID"]) == {1 + external.PTID_OFFSET, 2 + external.PTID_OFFSET}
    np.testing.assert_array_equal(data.readings.glucose[test["end_index"]], 200.0)
    np.testing.assert_array_equal(data.readings.patient[test["end_index"]], test["PtID"])
    assert data.readings.patient[data.episodes["reading_index"].iloc[-1]] == data.episodes["PtID"].iloc[-1]
    assert list(data.participants["original_PtID"]) == [1, 2, 3, 1, 2]
    # Training participants are only CITY's
    assert set(data.participants.loc[data.participants["split"] == "train", "cohort"]) == {external.DEVELOPMENT_COHORT}


class DayModel:
    """P(positive) = day / 10, read from the `day` column."""

    def predict_proba(self, X):
        p = X[:, external.DAY_COLUMN] / 10
        return np.column_stack([1 - p, p])


def test_predict_rows_averages_over_the_seven_weekdays_in_chunks():
    data = cohort([1, 2], ["test", "test"], n_per_patient=12)
    rows = np.arange(len(data.samples))
    averaged = external.predict_rows(DayModel(), data, "dave", rows, average_weekdays=True, chunk_size=7)
    np.testing.assert_allclose(averaged, np.mean(np.arange(7)) / 10, rtol=1e-6)
    as_given = external.predict_rows(DayModel(), data, "dave_context", rows, average_weekdays=False, chunk_size=7)
    np.testing.assert_allclose(as_given, 0.1)   # the day feature is 1 in the synthetic data
