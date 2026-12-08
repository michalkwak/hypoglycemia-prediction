"""Prediction times, targets, features, context factors and episodes for the model comparison."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import city
from ..city import hba1c_at
from ..features import dave_features, recent_slope
from ..series import HYPO_MG_DL, SPLIT_FRACTIONS, STEP_MINUTES, Readings, episode_onsets, hypo_class, split_participants

EXPERIMENT = "comparison"
INPUT_LENGTH = 72     # 6 h of 5-min readings, ending at the prediction time
FUTURE_STEPS = 12     # every prediction time has 60 min of complete future readings
TARGETS = {           # kind, first and last future reading (1 reading = 5 min)
    "within_0_15": ("within", 1, 3),
    "within_15_30": ("within", 4, 6),
    "within_30_45": ("within", 7, 9),
    "within_45_60": ("within", 10, 12),
    "within_0_30": ("within", 1, 6),
    "at_30": ("at", 6, 6),
}
DAVE_WINDOWS = ["within_0_15", "within_15_30", "within_30_45", "within_45_60"]
PAPER_TARGETS = ["within_0_30", "within_45_60", "at_30"]   # targets of the model grid and the cross-validation
ALARM_TARGET = "within_0_30"
EPISODE_SEPARATION_STEPS = 6   # a reading below 70 starts an episode if the 30 min before it had none


@dataclass
class ComparisonData:
    readings: Readings
    participants: pd.DataFrame
    samples: pd.DataFrame      # one row per prediction time
    features: pd.DataFrame     # Dave et al.'s features, aligned with samples
    episodes: pd.DataFrame     # reading_index, PtID, split
    hba1c_tests: pd.DataFrame
    cleaning_summary: pd.Series

    def rows(self, split):
        return np.flatnonzero(self.samples["split"].to_numpy() == split)

    def labels(self, target):
        return self.samples[f"{target}_class"].to_numpy()


def load(smoke=False, cohort=city, split=None):
    """All comparison data of a cohort (a module with load_cgm, load_hba1c_tests and load_participants, such as
    cgmhypo.city or cgmhypo.replace_bg).

    The participant split follows settings.SEED, unless `split` names one split for every participant (e.g. "test"
    for an external cohort).
    """
    cgm, cleaning_summary = cohort.load_cgm(smoke)
    readings = Readings.from_cgm(cgm)
    ends = readings.prediction_ends(INPUT_LENGTH, FUTURE_STEPS)
    future = readings.window(ends, np.arange(1, FUTURE_STEPS + 1))
    samples = pd.DataFrame({
        "PtID": readings.patient[ends],
        "end_index": ends,
        "time": readings.times[ends],
        "glucose": readings.glucose[ends],
        "slope": recent_slope(readings, ends),   # mg/dL per min over the last 15 min
        "min_next_30": future[:, :6].min(axis=1),
        "low_30_60": (future[:, 6:12] < HYPO_MG_DL).any(axis=1),
    })
    for name, (kind, first, last) in TARGETS.items():
        window = future[:, last - 1] if kind == "at" else future[:, first - 1:last].min(axis=1)
        samples[f"{name}_class"] = hypo_class(window)
    del future
    features = dave_features(readings, ends)
    samples["hour"] = features["hour"].astype(np.int8)

    hba1c_tests = cohort.load_hba1c_tests()
    participants = cohort.load_participants(np.unique(readings.patient), hba1c_tests)
    samples = samples.merge(participants[["PtID", "female", "age"]], on="PtID", how="left")
    samples["hba1c"] = hba1c_at(readings.patient[ends], readings.minutes[ends], hba1c_tests)
    if split is None:
        split_of = split_participants(participants["PtID"].to_numpy())
    else:
        split_of = pd.Series(split, index=participants["PtID"].to_numpy())
    participants["split"] = participants["PtID"].map(split_of)
    samples["split"] = samples["PtID"].map(split_of)

    episodes = pd.DataFrame({"reading_index": episode_onsets(readings, ends, EPISODE_SEPARATION_STEPS)})
    episodes["PtID"] = readings.patient[episodes["reading_index"]]
    episodes["split"] = episodes["PtID"].map(split_of)
    return ComparisonData(readings, participants, samples, features, episodes, hba1c_tests, cleaning_summary)


def split_summary(rows, episode_rows, people):
    not_low = rows["glucose"] >= HYPO_MG_DL
    days = len(rows) * STEP_MINUTES / 1440
    summary = {
        "participants": f"{people}",
        "prediction times": f"{len(rows):,}",
        "patient-days": f"{days:,.0f}",
        "current reading below 70 (%)": f"{100 * (~not_low).mean():.2f}",
        "episodes scored": f"{len(episode_rows):,}",
        "episodes per patient-day": f"{len(episode_rows) / days:.2f}",
    }
    for name in TARGETS:
        positive = rows[f"{name}_class"] >= 1
        summary[f"{name}: positive, not_low (%)"] = f"{100 * positive[not_low].mean():.2f}"
        summary[f"{name}: positive, all (%)"] = f"{100 * positive.mean():.2f}"
    return summary


def data_summary(data):
    samples, episodes, participants = data.samples, data.episodes, data.participants
    return pd.DataFrame({
        **{name: split_summary(samples[samples["split"] == name], episodes[episodes["split"] == name], (participants["split"] == name).sum())
           for name in SPLIT_FRACTIONS},
        "all": split_summary(samples, episodes, len(participants)),
    })


def hba1c_test_weekdays(data):
    """Weekdays of local HbA1c tests under CITY's shifted dates. Clinic visits fall on working days, so an even spread
    over all seven days would mean the shift broke the weekly cycle."""
    counts = data.hba1c_tests["time"].dt.day_name().value_counts().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], fill_value=0
    )
    return counts.rename("local HbA1c tests (shifted dates)").to_frame().T
