"""CGM readings as flat arrays: segments without gaps, prediction times, labels, participant split and episodes.

A new segment starts at each participant's first reading and after every interval longer than 7.5 min, that is,
after any missing 5-min reading. Input and target windows never cross a segment boundary.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import settings
from .city import to_minutes

GAP_MINUTES = 7.5        # a longer interval means at least one 5-min reading is missing
STEP_MINUTES = 5
HYPO_MG_DL = 70          # hypoglycaemia: below 70 mg/dL
SEVERE_MG_DL = 54        # level 2 hypoglycaemia: below 54 mg/dL
SPLIT_FRACTIONS = {"train": 0.70, "dev": 0.15, "test": 0.15}


@dataclass
class Readings:
    """All cleaned readings in participant and time order, with each reading's place in its segment."""
    patient: np.ndarray
    times: np.ndarray
    minutes: np.ndarray
    glucose: np.ndarray
    position: np.ndarray         # readings before this one in its segment
    remaining: np.ndarray        # readings after this one in its segment
    segment_length: np.ndarray   # length of this reading's segment

    @classmethod
    def from_cgm(cls, cgm):
        minutes = to_minutes(cgm["time"])
        patient = cgm["PtID"].to_numpy()
        starts_segment = np.r_[True, (patient[1:] != patient[:-1]) | (np.diff(minutes) > GAP_MINUTES)]
        segment = np.cumsum(starts_segment) - 1
        position = np.arange(len(cgm)) - np.flatnonzero(starts_segment)[segment]
        segment_length = np.bincount(segment)[segment]
        return cls(
            patient=patient, times=cgm["time"].to_numpy(), minutes=minutes, glucose=cgm["glucose"].to_numpy(),
            position=position, remaining=segment_length - 1 - position, segment_length=segment_length,
        )

    def __len__(self):
        return len(self.glucose)

    def prediction_ends(self, history, future):
        """Readings with `history - 1` earlier and at least `future` later readings in the same segment."""
        ends = np.flatnonzero((self.position >= history - 1) & (self.remaining >= future))
        assert (self.patient[ends - (history - 1)] == self.patient[ends + future]).all()
        return ends

    def window(self, ends, offsets):
        """Glucose at each end index plus each offset, as an array of shape (len(ends), len(offsets))."""
        return self.glucose[np.asarray(ends)[:, None] + np.asarray(offsets)]


def hypo_class(values, mild_includes_70=False):
    """0: not hypoglycaemic, 1: mild (54 up to 70 mg/dL), 2: severe (below 54 mg/dL).

    The thesis counts 70 mg/dL as not low. Shao et al.'s mild level is 54-70 mg/dL including 70, which the
    replication follows with mild_includes_70=True.
    """
    mild = values <= HYPO_MG_DL if mild_includes_70 else values < HYPO_MG_DL
    return np.where(values < SEVERE_MG_DL, 2, np.where(mild, 1, 0)).astype(np.int8)


def split_participants(patient_ids, fractions=SPLIT_FRACTIONS, seed=None):
    """Random participant-level split, as a Series from PtID to split name. Nobody appears in two splits."""
    shuffled = np.random.default_rng(settings.seed(seed)).permutation(np.asarray(patient_ids))
    n_train = round(fractions["train"] * len(shuffled))
    n_dev = round(fractions["dev"] * len(shuffled))
    split_of = pd.Series("test", index=shuffled)
    split_of.iloc[:n_train] = "train"
    split_of.iloc[n_train:n_train + n_dev] = "dev"
    return split_of


def episode_onsets(readings, prediction_ends, separation_steps=6, lead_steps=6):
    """Reading indices of hypoglycaemia episodes that a real-time alarm could have announced.

    An episode starts at a reading below 70 mg/dL with no reading below 70 in the `separation_steps` readings before
    it (same segment), so dips less than 30 min apart form one episode (Gadaleta et al., 2019). Only episodes whose
    `lead_steps` preceding readings are all prediction times are kept.
    """
    low = readings.glucose < HYPO_MG_DL
    low_before = np.r_[0, np.cumsum(low)]
    reading = np.arange(len(readings))
    earlier = np.maximum(reading - separation_steps, 0)
    onset = low & (readings.position >= separation_steps) & (low_before[reading] - low_before[earlier] == 0)
    is_prediction = np.zeros(len(readings), dtype=bool)
    is_prediction[prediction_ends] = True
    predictions_before = np.r_[0, np.cumsum(is_prediction)]
    scorable = onset & (predictions_before[reading] - predictions_before[np.maximum(reading - lead_steps, 0)] == lead_steps)
    return np.flatnonzero(scorable)
