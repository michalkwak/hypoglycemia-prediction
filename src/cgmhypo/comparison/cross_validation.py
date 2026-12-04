"""Participant-level cross-validation of the comparison models.

Folds: participants are sorted by their share of readings below 70 mg/dL and assigned in blocks of five to a random
permutation of the five folds, so every fold gets a similar mix of rarely and frequently hypoglycaemic people. For
fold k, its participants are the test set, 15 % of all participants drawn at random from the other folds are the
development set (early stopping and thresholds), and the rest train. Every participant is a test participant
exactly once.

Training: the same models, settings and recipes as the single split, once per fold. Nothing is tuned.

Evaluation of the out-of-fold predictions:
- Pooled: AUC and AP over all participants, with participant-bootstrap CIs (participants resampled across folds) and
  paired differences on the same resamples. Pooling scores from five fold models assumes their scores are on a
  comparable scale, which holds for the calibrated probabilities here; the per-fold results check it.
- Per fold: AUC and AP in each fold, their mean, SD and range, and how many folds favour one model over another.
- Operating point: each fold's threshold for 90 % sensitivity on its own development participants, applied to its
  test participants; counts are pooled.
- Early-warning alarms (alarm on every reading): each fold's threshold for 50/70/90 % of its development episodes
  detected at least 15 min ahead, applied to its test participants, pooled, with participant-bootstrap CIs.
  Secondary: the same under a 30-min snooze, with paired differences at 50 % (70 % is not reachable under a snooze).
- Calibration of the out-of-fold probabilities, pooled and per fold.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .. import metrics as m
from ..alarms import ALARM_RULES, alarm_bootstrap, alarm_outcomes, alarm_setup, choose_alarm_threshold, fire_alarms
from .. import settings
from ..atomic import atomic_path
from ..series import HYPO_MG_DL, STEP_MINUTES
from . import evaluation as ev
from .alarm_simulation import CI_METRICS, EARLY_TARGETS
from .data import ALARM_TARGET
from .evaluation import MODEL_LABELS
from .models import MODELS

N_FOLDS = 5
DEV_FRACTION = 0.15
OPERATING_SENSITIVITY = 0.90
EARLY_RULE = "every_reading"


def assign_folds(data, n_folds=N_FOLDS, seed=None):
    """Fold of every participant, stratified by their share of readings below 70 mg/dL."""
    low_share = pd.Series(data.readings.glucose < HYPO_MG_DL).groupby(data.readings.patient).mean()
    order = low_share.sort_values(kind="stable").index
    rng = np.random.default_rng(settings.seed(seed))
    blocks = -(-len(order) // n_folds)
    folds = np.concatenate([rng.permutation(n_folds) for _ in range(blocks)])[:len(order)]
    return pd.DataFrame({"PtID": order, "fold": folds, "readings below 70 (%)": 100 * low_share[order].to_numpy()}).sort_values("PtID")


def fold_splits(folds, dev_fraction=DEV_FRACTION, seed=None):
    """For every fold, a Series from PtID to train, dev or test."""
    n_dev, seed = round(dev_fraction * len(folds)), settings.seed(seed)
    splits = {}
    for k in sorted(folds["fold"].unique()):
        split_of = pd.Series("train", index=folds["PtID"].to_numpy())
        split_of.loc[folds.loc[folds["fold"] == k, "PtID"].to_numpy()] = "test"
        pool = folds.loc[folds["fold"] != k, "PtID"].to_numpy()
        split_of.loc[np.random.default_rng(seed + k).choice(pool, size=n_dev, replace=False)] = "dev"
        splits[k] = split_of
    return splits


def fold_data(data, split_of):
    """The comparison data with the fold's split."""
    return replace(
        data,
        participants=data.participants.assign(split=data.participants["PtID"].map(split_of)),
        samples=data.samples.assign(split=data.samples["PtID"].map(split_of)),
        episodes=data.episodes.assign(split=data.episodes["PtID"].map(split_of)),
    )


def fold_dir(cv_dir, k):
    return cv_dir / f"fold_{k}"


def is_trained(cv_dir, splits, model, target):
    """True if the model has test and development probabilities in every fold (references always do)."""
    if MODELS[model].family == "reference":
        return True
    window = ev.EVALUATION_TARGETS.get(target, (target, 1))[0]
    return all((fold_dir(cv_dir, k) / model / window / f"probabilities_{split}.npy").exists() for k in splits for split in ["dev", "test"])


def fold_summary(data, splits):
    rows = {}
    for k, split_of in splits.items():
        split = data.samples["PtID"].map(split_of)
        test = data.samples[split == "test"]
        rows[f"fold {k}"] = {
            **{f"{name} participants": int((split_of == name).sum()) for name in ["train", "dev", "test"]},
            "test prediction times": f"{len(test):,}",
            "test: current reading below 70 (%)": round(100 * (test["glucose"] < HYPO_MG_DL).mean(), 2),
            "test: below 70 within 30 min (%)": round(100 * (test["within_0_30_class"] >= 1).mean(), 2),
        }
    return pd.DataFrame(rows)


class Pooled:
    """Out-of-fold scores over all prediction times, and every fold's development scores."""

    def __init__(self, data, cv_dir, splits):
        self.cv_dir, self.splits = cv_dir, splits
        self.full = data.samples[ev.EVALUATION_COLUMNS].reset_index(drop=True)
        self.fold = np.full(len(self.full), -1)
        self.rows = {}
        for k, split_of in splits.items():
            split = data.samples["PtID"].map(split_of).to_numpy()
            self.rows[k] = {name: np.flatnonzero(split == name) for name in ["dev", "test"]}
            self.fold[self.rows[k]["test"]] = k
        assert (self.fold >= 0).all()

    def scores(self, model, target):
        """Out-of-fold test scores aligned with `full`, and the development scores of every fold."""
        oof, dev = np.full(len(self.full), np.nan), {}
        for k, rows in self.rows.items():
            for split in ["dev", "test"]:
                table = {split: self.full.iloc[rows[split]].reset_index(drop=True)}
                score = ev.model_scores(fold_dir(self.cv_dir, k), table, model, target, split)
                if split == "test":
                    oof[rows["test"]] = score
                else:
                    dev[k] = score
        return oof, dev

    def operating_thresholds(self, dev, target, view, goal=OPERATING_SENSITIVITY):
        """Per prediction time: the threshold of its fold, set for `goal` sensitivity on the fold's development set."""
        thresholds = np.empty(len(self.full))
        positive = ev.positives(self.full, target)
        for k, rows in self.rows.items():
            dev_table = self.full.iloc[rows["dev"]]
            mask = ev.view_mask(dev_table, view)
            thresholds[rows["test"]] = m.threshold_for_sensitivity(dev[k][mask], positive[rows["dev"]][mask], goal)
        return thresholds


def _pooled_metrics(pooled, model, target, view):
    oof, dev = pooled.scores(model, target)
    full = pooled.full
    mask = ev.view_mask(full, view)
    score, positive = oof[mask], ev.positives(full, target)[mask]
    threshold, fold = pooled.operating_thresholds(dev, target, view)[mask], pooled.fold[mask]
    days = ev.time_mask(full, view).sum() * STEP_MINUTES / 1440
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    row = {"model": model, "target": target, "view": view, "predictions": len(score), "positives": n_pos, "prevalence": n_pos / len(score)}

    groups = m.TieGroups(score)
    pos, neg = groups.counts(positive)
    auc, delong_low, delong_high = m.delong_auc(positive, score)
    bootstrap = m.patient_bootstrap(groups, positive, full["PtID"].to_numpy()[mask])
    row.update({
        "auc": auc, "auc_delong_low": delong_low, "auc_delong_high": delong_high,
        "auc_bootstrap_low": np.nanpercentile(bootstrap["auc"], 2.5), "auc_bootstrap_high": np.nanpercentile(bootstrap["auc"], 97.5),
        "average_precision": m.average_precision_from_counts(pos, neg),
        "average_precision_bootstrap_low": np.nanpercentile(bootstrap["average_precision"], 2.5),
        "average_precision_bootstrap_high": np.nanpercentile(bootstrap["average_precision"], 97.5),
    })
    for k in sorted(pooled.rows):
        in_fold = fold == k
        fold_groups = m.TieGroups(score[in_fold])
        fold_pos, fold_neg = fold_groups.counts(positive[in_fold])
        row[f"fold{k}_auc"] = m.auc_from_counts(fold_pos, fold_neg)
        row[f"fold{k}_average_precision"] = m.average_precision_from_counts(fold_pos, fold_neg)
    alarm = score >= threshold
    true_positives, false_positives = (alarm & positive).sum(), (alarm & ~positive).sum()
    key = f"sens{round(100 * OPERATING_SENSITIVITY)}"
    row.update({
        f"{key}_sensitivity": true_positives / n_pos,
        f"{key}_specificity": 1 - false_positives / n_neg,
        f"{key}_precision": true_positives / (true_positives + false_positives) if true_positives + false_positives else np.nan,
        f"{key}_false_alarms_per_day": false_positives / days,
    })
    return row, bootstrap


def _evaluate_and_cache(pooled, combos, seed, n_bootstrap):
    settings.SEED, m.N_BOOTSTRAP = seed, n_bootstrap   # worker processes start with the module defaults
    for model, target, view in combos:
        row, bootstrap = _pooled_metrics(pooled, model, target, view)
        stem = pooled.cv_dir / "evaluation" / f"{model}__{target}__{view}"
        with atomic_path(stem.with_suffix(".npz")) as partial:
            np.savez(partial, **bootstrap)
        with atomic_path(stem.with_suffix(".csv")) as partial:   # last: marks the combination done
            pd.DataFrame([row]).to_csv(partial, index=False)


def evaluate_pooled(pooled, combos, n_jobs=6):
    """Pooled metrics for (model, target, view) combinations, cached in `evaluation/` (delete it after retraining).

    Same return format as evaluation.evaluate_all, so its tables and paired differences apply unchanged.
    """
    evaluation_dir = pooled.cv_dir / "evaluation"
    evaluation_dir.mkdir(exist_ok=True)
    trained = [c for c in combos if is_trained(pooled.cv_dir, pooled.splits, c[0], c[1])]
    todo = [c for c in trained if not (evaluation_dir / f"{c[0]}__{c[1]}__{c[2]}.csv").exists()]
    if todo:
        print(f"Scoring {len(todo)} pooled model x target x view combinations", flush=True)
        n_jobs = max(1, min(n_jobs, len(todo)))
        Parallel(n_jobs=n_jobs)(delayed(_evaluate_and_cache)(pooled, todo[i::n_jobs], settings.SEED, m.N_BOOTSTRAP) for i in range(n_jobs))
    rows, bootstraps = [], {}
    for model, target, view in trained:
        stem = evaluation_dir / f"{model}__{target}__{view}"
        rows.append(pd.read_csv(stem.with_suffix(".csv")).iloc[0].to_dict())
        bootstraps[(model, target, view)] = dict(np.load(stem.with_suffix(".npz")))
    return pd.DataFrame(rows), bootstraps


def fold_table(metrics, folds):
    """Per-fold AUC and AP: mean (SD) and range over folds."""
    rows = []
    for _, r in metrics.iterrows():
        row = {"model": MODEL_LABELS[r["model"]], "target": r["target"], "view": r["view"]}
        for metric, label in [("auc", "AUC"), ("average_precision", "AP")]:
            values = 100 * np.array([r[f"fold{k}_{metric}"] for k in folds])
            row[f"{label} per fold, mean (SD)"] = f"{values.mean():.2f} ({values.std(ddof=1):.2f})"
            row[f"{label} per fold, range"] = f"{values.min():.2f}-{values.max():.2f}"
            row[f"{label} pooled"] = f"{100 * r[metric]:.2f}"
        rows.append(row)
    return pd.DataFrame(rows).set_index(["target", "view", "model"]).sort_index()


def calibration_table(pooled, models, targets, views=("all", "not_low")):
    """Calibration of the out-of-fold probabilities (see evaluation.calibration_metrics), pooled and per fold.

    Pooling scores from five fold models assumes they are on a comparable scale; similar per-fold intercepts and
    slopes support that.
    """
    rows = []
    for model in models:
        if not MODELS[model].probabilistic:
            continue
        for target in targets:
            if not is_trained(pooled.cv_dir, pooled.splits, model, target):
                continue
            oof, _ = pooled.scores(model, target)
            positive = ev.positives(pooled.full, target)
            for view in views:
                mask = ev.view_mask(pooled.full, view)
                parts = {"pooled": mask, **{f"fold {k}": mask & (pooled.fold == k) for k in sorted(pooled.rows)}}
                for part, rows_in in parts.items():
                    rows.append({"model": MODEL_LABELS[model], "target": target, "view": view, "fold": part,
                                 **ev.calibration_metrics(oof[rows_in], positive[rows_in])})
    return pd.DataFrame(rows).set_index(["model", "target", "view", "fold"]).round(4)


def fold_paired_differences(metrics, folds, pairs):
    """Per-fold differences between two models: mean and range, and the number of folds where the first is higher."""
    indexed = metrics.set_index(["model", "target", "view"])
    rows = []
    for first, second in pairs:
        for target, view in sorted({(t, v) for (_, t, v) in indexed.index}):
            if (first, target, view) not in indexed.index or (second, target, view) not in indexed.index:
                continue
            for metric, label in [("auc", "AUC"), ("average_precision", "AP")]:
                difference = 100 * np.array([indexed.loc[(first, target, view), f"fold{k}_{metric}"] - indexed.loc[(second, target, view), f"fold{k}_{metric}"]
                                             for k in folds])
                rows.append({
                    "comparison": f"{MODEL_LABELS[first]} - {MODEL_LABELS[second]}", "target": target, "view": view, "metric": label,
                    "mean difference": difference.mean(), "smallest": difference.min(), "largest": difference.max(),
                    "folds where first is higher": f"{(difference > 0).sum()}/{len(difference)}",
                })
    return pd.DataFrame(rows).set_index(["comparison", "target", "view", "metric"]).round(2)


def pooled_early_alarms(data, pooled, models, targets=EARLY_TARGETS, rule_name=EARLY_RULE):
    """Early-warning alarms with fold-specific thresholds, pooled over all participants.

    Returns results in the format of alarm_simulation.run_early, so its summary and paired differences apply.
    """
    rule = ALARM_RULES[rule_name]
    full, minutes = pooled.full, data.readings.minutes
    true_alarm = full[f"{ALARM_TARGET}_class"].to_numpy() >= 1
    onsets = data.episodes["reading_index"].to_numpy()
    test_setup = alarm_setup(full, minutes, onsets, data.readings.patient[onsets], true_alarm)
    dev_setups = {}
    for k, rows in pooled.rows.items():
        dev_participants = full["PtID"].to_numpy()[rows["dev"]]
        dev_onsets = onsets[np.isin(data.readings.patient[onsets], dev_participants)]
        dev_setups[k] = alarm_setup(full.iloc[rows["dev"]].reset_index(drop=True), minutes, dev_onsets,
                                    data.readings.patient[dev_onsets], true_alarm[rows["dev"]])
    results, bootstraps = [], {}
    for model in models:
        if not is_trained(pooled.cv_dir, pooled.splits, model, ALARM_TARGET):
            continue
        oof, dev = pooled.scores(model, ALARM_TARGET)
        for target in targets:
            thresholds, reached, dev_detected = np.empty(len(full)), [], []
            for k, rows in pooled.rows.items():
                threshold, ok = choose_alarm_threshold(dev[k], dev_setups[k], rule, target, metric="detected_15_min_ahead")
                thresholds[rows["test"]] = threshold
                reached.append(ok)
                dev_detected.append(alarm_outcomes(fire_alarms(dev[k], threshold, dev_setups[k], **rule), dev_setups[k])["detected_15_min_ahead"])
            fired = fire_alarms(oof, thresholds, test_setup, **rule)
            bootstrap = alarm_bootstrap(fired, test_setup, m.N_BOOTSTRAP)
            bootstraps[(model, rule_name, target)] = bootstrap
            results.append({
                "early detection target": target, "model": MODEL_LABELS[model], "alarm rule": rule_name, "threshold": np.nan,
                "dev detected >= 15 min ahead": float(np.mean(dev_detected)), "target reached on dev": all(reached),
                **alarm_outcomes(fired, test_setup),
                **{f"{name}_low": bootstrap[name].quantile(0.025) for name in CI_METRICS},
                **{f"{name}_high": bootstrap[name].quantile(0.975) for name in CI_METRICS},
            })
    return pd.DataFrame(results), bootstraps


# Primary endpoints, comparisons and decision rule of docs/analysis_plan_paper.md (Sections 6 and 7)
PRIMARY_COMPARISONS = [("bilstm", "random_forest", ["E1", "E2"]), ("bilstm", "xgboost", ["E1", "E2"]),
                       ("random_forest", "slope_extrapolation", ["E2"])]
MARGINS = {"E1": 3.0, "E2": 0.25}   # AP points; false alarms per patient-day
E1_KEY = ("within_0_30", "not_low")
E2_KEY = (EARLY_RULE, 0.7)


def classify(point, low, high, margin):
    """Decision rule of the analysis plan for one paired difference and its CI, checked in this order: a CI that
    excludes 0 means a difference (practically relevant or small); otherwise a CI within the margin means
    equivalence; otherwise inconclusive."""
    if low > 0 or high < 0:
        return "different" if abs(point) > margin else "small difference"
    if -margin <= low and high <= margin:
        return "equivalent"
    return "inconclusive"


def primary_endpoints(metrics, bootstraps, early_results, early_bootstraps):
    """Paired differences for the primary comparisons with 95 % and Bonferroni-adjusted 99 % CIs, classified by the
    analysis plan's decision rule. Also reported: the classification under the 99 % CI, and under half and double
    the margin (95 % CI)."""
    indexed = metrics.set_index(["model", "target", "view"])
    early = early_results.set_index(["model", "alarm rule", "early detection target"])
    rows = []
    for first, second, endpoints in PRIMARY_COMPARISONS:
        for endpoint in endpoints:
            row = {"comparison": f"{MODEL_LABELS[first]} - {MODEL_LABELS[second]}", "endpoint": endpoint}
            if endpoint == "E1":
                keys = [(name, *E1_KEY) for name in (first, second)]
                if not all(key in bootstraps for key in keys):
                    continue
                point = 100 * (indexed.loc[keys[0], "average_precision"] - indexed.loc[keys[1], "average_precision"])
                difference = 100 * (bootstraps[keys[0]]["average_precision"] - bootstraps[keys[1]]["average_precision"])
                row["measure"] = "AP (percentage points), within_0_30, not_low"
            else:
                keys = [(name, *E2_KEY) for name in (first, second)]
                if not all(key in early_bootstraps for key in keys):
                    continue
                labels = [(MODEL_LABELS[name], E2_KEY[0], E2_KEY[1]) for name in (first, second)]
                if not all(bool(early.loc[label, "target reached on dev"]) for label in labels):
                    rows.append({**row, "measure": "false alarms per patient-day", "decision (95% CI)": "target not reached"})
                    continue
                point = early.loc[labels[0], "false_alarms_per_day"] - early.loc[labels[1], "false_alarms_per_day"]
                difference = early_bootstraps[keys[0]]["false_alarms_per_day"].to_numpy() - early_bootstraps[keys[1]]["false_alarms_per_day"].to_numpy()
                row["measure"] = "false alarms per patient-day, 70 % detected >= 15 min ahead, every_reading"
            difference = difference[np.isfinite(difference)]
            low95, high95, low99, high99 = np.percentile(difference, [2.5, 97.5, 0.5, 99.5])
            margin = MARGINS[endpoint]
            rows.append({
                **row, "margin": margin, "difference": point,
                "95% CI low": low95, "95% CI high": high95, "99% CI low": low99, "99% CI high": high99,
                "decision (95% CI)": classify(point, low95, high95, margin),
                "decision (99% CI)": classify(point, low99, high99, margin),
                "decision, half margin": classify(point, low95, high95, margin / 2),
                "decision, double margin": classify(point, low95, high95, 2 * margin),
            })
    return pd.DataFrame(rows).set_index(["comparison", "endpoint"]).round(3)
