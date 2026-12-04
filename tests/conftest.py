"""Synthetic CGM data for the tests. No test reads the CITY tables."""
import numpy as np
import pandas as pd
import pytest

from cgmhypo.series import Readings

START = pd.Timestamp("2026-01-05 00:00")   # a Monday


def make_cgm(patients, minutes, glucose):
    """A CGM table like city.load_cgm returns: PtID, time, glucose, sorted by participant and time."""
    return pd.DataFrame({
        "PtID": np.asarray(patients),
        "time": START + pd.to_timedelta(np.asarray(minutes, dtype=float), unit="min"),
        "glucose": np.asarray(glucose, dtype=float),
    })


def make_readings(patients, minutes, glucose):
    return Readings.from_cgm(make_cgm(patients, minutes, glucose))


def regular_readings(glucose, patient=1):
    """One participant, one segment, readings every 5 min."""
    glucose = np.asarray(glucose, dtype=float)
    return make_readings(np.full(len(glucose), patient), 5 * np.arange(len(glucose)), glucose)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def random_readings(rng):
    """Several participants with random gaps, so that there are many short and long segments."""
    patients, minutes, glucose = [], [], []
    for patient in range(1, 6):
        steps = rng.choice([5.0, 4.6, 5.4, 7.5], size=400)
        steps[rng.random(400) < 0.015] = rng.choice([7.6, 10.0, 30.0])   # a few gaps
        patients.append(np.full(400, patient))
        minutes.append(np.cumsum(steps))
        glucose.append(np.clip(120 + np.cumsum(rng.normal(0, 4, 400)), 39, 401))
    return make_readings(np.concatenate(patients), np.concatenate(minutes), np.concatenate(glucose))
