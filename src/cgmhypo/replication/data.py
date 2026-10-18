"""Samples for the Shao et al. protocol: one target reading 30 min after the end of a 72-reading input window."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..bilstm import SHAO_PAPER, STABILISED
from ..city import hba1c_at, load_cgm, load_hba1c_tests, load_participants
from ..series import SPLIT_FRACTIONS, Readings, hypo_class, split_participants
from ..published import SHAO_TABLE1

EXPERIMENT = "shao_replication"
INPUT_LENGTH = 72          # 6 h of 5-min readings
HORIZON_STEPS = 6          # 30 min
CLASS_NAMES = ["non_hypo", "mild", "severe"]
LEVELS = ["mild", "severe", "below_70"]
TARGET_SENSITIVITY = {"mild": 0.90, "severe": 0.95, "below_70": 0.90}
REFERENCE = "last_reading"

PAPER_RUN = "early_stop_val_accuracy"
RUNS = {
    PAPER_RUN: SHAO_PAPER,
    "early_stop_val_loss": replace(SHAO_PAPER, monitor="val_loss"),
}
STABILISED_RUNS = {"stabilised": STABILISED}   # gradient clipping, learning-rate reduction, early stopping on dev loss


@dataclass
class ReplicationData:
    readings: Readings
    participants: pd.DataFrame
    samples: pd.DataFrame
    cleaning_summary: pd.Series

    def rows(self, split):
        return np.flatnonzero(self.samples["split"].to_numpy() == split)

    def describe(self):
        segment_length, position = self.readings.segment_length, self.readings.position
        n_segments = (position == 0).sum()
        long_segments = ((position == 0) & (segment_length >= INPUT_LENGTH)).sum()
        horizon = self.samples["horizon_minutes"].quantile([0.001, 0.5, 0.999]).round(2).to_dict()
        return "\n".join([
            f"{len(self.readings):,} readings from {len(self.participants)} participants in {n_segments:,} segments",
            f"{long_segments:,} segments of at least 6 h hold {(segment_length >= INPUT_LENGTH).mean():.1%} of the readings",
            f"{len(self.samples):,} targets ({len(self.samples) / len(self.readings):.1%} of readings)",
            f"Time from last input reading to target (min): {horizon}",
        ])


def load(smoke=False):
    cgm, cleaning_summary = load_cgm(smoke)
    readings = Readings.from_cgm(cgm)
    ends = readings.prediction_ends(INPUT_LENGTH, HORIZON_STEPS)   # last input reading
    targets = ends + HORIZON_STEPS
    hba1c_tests = load_hba1c_tests()
    participants = load_participants(np.unique(readings.patient), hba1c_tests)
    samples = pd.DataFrame({
        "PtID": readings.patient[targets],
        "end_index": ends,
        "target_time": readings.times[targets],
        "horizon_minutes": readings.minutes[targets] - readings.minutes[ends],
        "last_glucose": readings.glucose[ends],
        "target_glucose": readings.glucose[targets],
        "label": hypo_class(readings.glucose[targets], mild_includes_70=True),
    }).merge(participants[["PtID", "female", "age"]], on="PtID", how="left")
    samples["hba1c"] = hba1c_at(readings.patient[ends], readings.minutes[ends], hba1c_tests)
    split_of = split_participants(participants["PtID"].to_numpy())
    participants["split"] = participants["PtID"].map(split_of)
    samples["split"] = samples["PtID"].map(split_of)
    return ReplicationData(readings, participants, samples, cleaning_summary)


def _characteristics(group_participants, group_samples):
    counts = group_samples["label"].value_counts().reindex([0, 1, 2], fill_value=0)
    return {
        "Participants": f"{len(group_participants)}",
        "Age (years), mean (SD)": f"{group_participants['age'].mean():.2f} ({group_participants['age'].std():.2f})",
        "Women, n (%)": f"{group_participants['female'].sum():.0f} ({100 * group_participants['female'].mean():.2f})",
        "Non-hypoglycaemia targets": f"{counts[0]:,}",
        "Mild hypoglycaemia targets": f"{counts[1]:,}",
        "Severe hypoglycaemia targets": f"{counts[2]:,}",
        "Mild, % of targets": f"{100 * counts[1] / counts.sum():.2f}",
        "Severe, % of targets": f"{100 * counts[2] / counts.sum():.2f}",
        "HbA1c (%), mean (SD)": f"{group_participants['baseline_hba1c'].mean():.2f} ({group_participants['baseline_hba1c'].std():.2f})",
    }


def data_characteristics(data):
    """CITY splits next to Shao et al.'s Table 1. CITY ages are at enrolment and HbA1c is the first local test."""
    participants, samples = data.participants, data.samples
    columns = {
        f"CITY {name}": _characteristics(participants[participants["split"] == name], samples[samples["split"] == name])
        for name in SPLIT_FRACTIONS
    }
    columns["CITY all"] = _characteristics(participants, samples)
    return pd.DataFrame({**columns, **SHAO_TABLE1})
