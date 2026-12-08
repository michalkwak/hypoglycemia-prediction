"""External validation on REPLACE-BG (docs/analysis_plan_paper.md, Section 10).

The models are trained once on the CITY training participants of the run's split (seed 42: the same split as the
single-split comparison) and applied unchanged to every REPLACE-BG participant. Thresholds come from the CITY
development participants. No REPLACE-BG data are used for training, early stopping or thresholds.

Data: one ComparisonData holds both cohorts, so the comparison's training and evaluation code runs unchanged:
- `train` and `dev`: the CITY training and development participants;
- `test`: every REPLACE-BG participant;
- CITY's own test participants get the split DEVELOPMENT_TEST and are not used.
CITY rows come first and in their original order, so the CITY models are fitted to exactly the rows of the
single-split comparison. REPLACE-BG participant IDs are shifted by PTID_OFFSET, because both cohorts number their
participants from 1; `participants` keeps the original ID and the cohort.

Unknown weekday: REPLACE-BG has no calendar dates. For models whose inputs include Dave et al.'s `day` feature, the
predicted probability is averaged over the seven weekdays. The averaged model is the one validated, so its
thresholds are also set with averaged predictions on the CITY development participants.
"""
import time

import numpy as np
import pandas as pd
import torch

from .. import replace_bg, tabular
from ..atomic import atomic_path
from ..features import DAVE_FEATURES
from ..series import Readings
from . import data as cd
from .evaluation import MODEL_LABELS
from .models import MODELS, feature_matrix, feature_names

EXPERIMENT = "external_validation"
DEVELOPMENT_COHORT, EXTERNAL_COHORT = "CITY", "REPLACE-BG"
DEVELOPMENT_TEST = "unused"     # split of CITY's own test participants
PTID_OFFSET = 1_000_000
WEEKDAY_FEATURE_SETS = {"dave", "dave_context"}
DAY_COLUMN = DAVE_FEATURES.index("day")   # the same column in both feature sets
N_WEEKDAYS = 7
CHUNK_SIZE = 1_000_000


def combine(development, external):
    """One ComparisonData: the development cohort's train and dev participants, and the external cohort as test."""
    n_readings = len(development.readings)
    readings = Readings(**{
        name: np.concatenate([getattr(development.readings, name), getattr(external.readings, name) + (PTID_OFFSET if name == "patient" else 0)])
        for name in ["patient", "minutes", "glucose", "position", "remaining", "segment_length"]
    }, times=np.concatenate([development.readings.times, external.readings.times.astype(development.readings.times.dtype)]))

    def shifted(frame, cohort, index_column=None):
        frame = frame.assign(PtID=frame["PtID"] + PTID_OFFSET) if cohort == EXTERNAL_COHORT else frame.copy()
        if index_column and cohort == EXTERNAL_COHORT:
            frame[index_column] = frame[index_column] + n_readings
        if "split" in frame and cohort == DEVELOPMENT_COHORT:
            frame["split"] = frame["split"].replace({"test": DEVELOPMENT_TEST})
        return frame

    participants = pd.concat([
        shifted(development.participants, DEVELOPMENT_COHORT).assign(cohort=DEVELOPMENT_COHORT, original_PtID=development.participants["PtID"]),
        shifted(external.participants, EXTERNAL_COHORT).assign(cohort=EXTERNAL_COHORT, original_PtID=external.participants["PtID"]),
    ], ignore_index=True)
    return cd.ComparisonData(
        readings=readings,
        participants=participants,
        samples=pd.concat([shifted(development.samples, DEVELOPMENT_COHORT), shifted(external.samples, EXTERNAL_COHORT, "end_index")], ignore_index=True),
        features=pd.concat([development.features, external.features], ignore_index=True),
        episodes=pd.concat([shifted(development.episodes, DEVELOPMENT_COHORT), shifted(external.episodes, EXTERNAL_COHORT, "reading_index")],
                           ignore_index=True),
        hba1c_tests=pd.concat([development.hba1c_tests, shifted(external.hba1c_tests, EXTERNAL_COHORT)], ignore_index=True),
        cleaning_summary=pd.concat({DEVELOPMENT_COHORT: development.cleaning_summary, EXTERNAL_COHORT: external.cleaning_summary},
                                   axis=1).astype("Int64"),
    )


def load(smoke=False):
    """CITY (split of settings.SEED) and REPLACE-BG as one ComparisonData; see the module docstring."""
    return combine(cd.load(smoke), cd.load(smoke, cohort=replace_bg, split="test"))


def data_summary(data):
    samples, episodes, participants = data.samples, data.episodes, data.participants
    columns = {"CITY train": "train", "CITY dev": "dev", "REPLACE-BG": "test"}
    return pd.DataFrame({
        label: cd.split_summary(samples[samples["split"] == split], episodes[episodes["split"] == split], (participants["split"] == split).sum())
        for label, split in columns.items()
    })


def participant_summary(data):
    """Age, sex and baseline HbA1c of the participants used, per cohort and split."""
    used = data.participants[data.participants["split"] != DEVELOPMENT_TEST]
    return used.groupby(["cohort", "split"]).agg(
        participants=("PtID", "size"), female_percent=("female", lambda x: 100 * x.mean()),
        age_median=("age", "median"), age_min=("age", "min"), age_max=("age", "max"),
        baseline_hba1c_mean=("baseline_hba1c", "mean"),
    ).round(1)


def predict_rows(model, data, features, rows, average_weekdays, chunk_size=CHUNK_SIZE):
    """P(positive) for the given sample rows, built and predicted in chunks; averaged over the weekdays if asked."""
    probabilities = np.empty(len(rows), dtype=np.float32)
    for start in range(0, len(rows), chunk_size):
        part = rows[start:start + chunk_size]
        X = feature_matrix(data, features, part)
        if average_weekdays:
            total = np.zeros(len(part))
            for day in range(N_WEEKDAYS):
                X[:, DAY_COLUMN] = day
                total += tabular.predict(model, X)
            probabilities[start:start + len(part)] = total / N_WEEKDAYS
        else:
            probabilities[start:start + len(part)] = tabular.predict(model, X)
    return probabilities


def fit_tabular(data, results_dir, model_name, targets, parameters=None, cache=None):
    """Fit one tabular model per target on the training participants and save its development and test
    probabilities, importances and fit details, in the layout of comparison.training.fit_tabular.

    `cache` (a dict) keeps the most recent representation's training and development matrices between calls.
    """
    model = MODELS[model_name]
    cache = {} if cache is None else cache
    rows = {split: data.rows(split) for split in ["train", "dev", "test"]}
    average_weekdays = model.features in WEEKDAY_FEATURE_SETS
    for target in targets:
        run_dir = results_dir / model_name / target
        run_dir.mkdir(parents=True, exist_ok=True)
        if all((run_dir / name).exists() for name in ["probabilities_dev.npy", "probabilities_test.npy", "feature_importance.csv"]):
            continue
        started = time.time()
        if cache.get("features") != model.features:
            cache.clear()   # free the previous representation first
            cache.update({split: feature_matrix(data, model.features, rows[split]) for split in ["train", "dev"]}, features=model.features)
        y = data.labels(target) >= 1
        fitted, importance, details = tabular.fit(model.family, cache["train"], y[rows["train"]], cache["dev"], y[rows["dev"]],
                                                  parameters, use_gpu=torch.cuda.is_available())
        for split in ["dev", "test"]:
            with atomic_path(run_dir / f"probabilities_{split}.npy") as partial:
                np.save(partial, predict_rows(fitted, data, model.features, rows[split], average_weekdays))
        del fitted
        with atomic_path(run_dir / "fit.csv") as partial:
            pd.Series({**details, "weekday averaged": average_weekdays, "seconds": time.time() - started}).to_csv(partial, header=["value"])
        with atomic_path(run_dir / "feature_importance.csv") as partial:   # last: marks the model finished
            importance.set_axis(feature_names(model.features)).to_csv(partial)
        print(f"{model_name} {target}: {time.time() - started:.0f} s", flush=True)
    return cache


def _with_ci(value, low, high, scale=100, digits=2):
    return f"{scale * value:.{digits}f} ({scale * low:.{digits}f}-{scale * high:.{digits}f})"


def transfer_table(external_metrics, development_metrics, view="not_low"):
    """AUC and AP of every model on the CITY cross-validation (pooled out-of-fold) and on REPLACE-BG, and the change."""
    external, development = (metrics.set_index(["model", "target", "view"]) for metrics in (external_metrics, development_metrics))
    rows = []
    for key in external.index:
        if key[2] != view or key not in development.index:
            continue
        e, d = external.loc[key], development.loc[key]
        row = {"target": key[1], "model": MODEL_LABELS[key[0]],
               "prevalence CITY (%)": round(100 * d["prevalence"], 2), "prevalence REPLACE-BG (%)": round(100 * e["prevalence"], 2)}
        for metric, label in [("auc", "AUC"), ("average_precision", "AP")]:
            row[f"{label} CITY CV"] = _with_ci(d[metric], d[f"{metric}_bootstrap_low"], d[f"{metric}_bootstrap_high"])
            row[f"{label} REPLACE-BG"] = _with_ci(e[metric], e[f"{metric}_bootstrap_low"], e[f"{metric}_bootstrap_high"])
            row[f"{label} change"] = round(100 * (e[metric] - d[metric]), 2)
        rows.append(row)
    return pd.DataFrame(rows).set_index(["target", "model"])


def alarm_transfer_table(external_early, development_early, rule="every_reading"):
    """False alarms per patient-day and early detection at each early-detection target, CITY CV vs. REPLACE-BG."""
    keys = ["early detection target", "model", "alarm rule"]
    external, development = (early.set_index(keys) for early in (external_early, development_early))
    rows = []
    for key in external.index:
        if key[2] != rule or key not in development.index:
            continue
        e, d = external.loc[key], development.loc[key]
        rows.append({
            "early detection target": key[0], "model": key[1],
            "false alarms per patient-day, CITY CV": _with_ci(d["false_alarms_per_day"], d["false_alarms_per_day_low"], d["false_alarms_per_day_high"], 1),
            "false alarms per patient-day, REPLACE-BG": _with_ci(e["false_alarms_per_day"], e["false_alarms_per_day_low"], e["false_alarms_per_day_high"], 1),
            "detected >= 15 min ahead (%), CITY CV": round(100 * d["detected_15_min_ahead"], 1),
            "detected >= 15 min ahead (%), REPLACE-BG": round(100 * e["detected_15_min_ahead"], 1),
        })
    return pd.DataFrame(rows).set_index(["early detection target", "model"])
