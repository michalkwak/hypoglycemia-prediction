"""Scoring every model, target and view on the test participants, and the result tables.

Thresholds for the operating points are set on the development participants for 80, 90 or 95 % sensitivity and
applied unchanged to the test participants. False positives per patient-day count every 5-min prediction, so they are
far more than the alarms a patient would hear; the alarm simulation gives that number. The Youden threshold is set on
the test set itself and is only used to compare with Dave et al.'s Table 3.
"""
import numpy as np
import pandas as pd

from .. import metrics as m
from ..published import DAVE_PUBLISHED
from ..series import HYPO_MG_DL, STEP_MINUTES
from .data import TARGETS

MODELS = ["bilstm", "random_forest", "last_reading"]
MODEL_LABELS = {"bilstm": "BiLSTM (Shao)", "random_forest": "Random forest (Dave)", "last_reading": "Last reading"}
VIEWS = ["not_low", "all"]
OPERATING_SENSITIVITIES = [0.80, 0.90, 0.95]


def evaluation_tables(data):
    columns = ["PtID", "end_index", "glucose", "min_next_30", "low_30_60", *[f"{name}_class" for name in TARGETS]]
    return {split: data.samples.iloc[data.rows(split)][columns].reset_index(drop=True) for split in ["dev", "test"]}


def model_scores(results_dir, tables, model, target, split):
    """Risk score for 'below 70' (higher = riskier), aligned with tables[split]; None if the model is not trained."""
    if model == "last_reading":
        return -tables[split]["glucose"].to_numpy(dtype=float)
    path = results_dir / model / target / f"probabilities_{split}.npy"
    if not path.exists():
        return None
    probabilities = np.load(path).astype(float)
    return probabilities[:, 1] + probabilities[:, 2] if probabilities.ndim == 2 else probabilities


def view_mask(table, view):
    return (table["glucose"] >= HYPO_MG_DL).to_numpy() if view == "not_low" else np.ones(len(table), dtype=bool)


def evaluate(results_dir, tables, model, target, view):
    test, dev = tables["test"], tables["dev"]
    score, dev_score = model_scores(results_dir, tables, model, target, "test"), model_scores(results_dir, tables, model, target, "dev")
    if score is None:
        return None, None
    test_days = len(test) * STEP_MINUTES / 1440
    mask, dev_mask = view_mask(test, view), view_mask(dev, view)
    positive = (test[f"{target}_class"].to_numpy() >= 1)[mask]
    dev_positive = (dev[f"{target}_class"].to_numpy() >= 1)[dev_mask]
    score, dev_score = score[mask], dev_score[dev_mask]
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    row = {"model": model, "target": target, "view": view, "predictions": len(score), "positives": n_pos, "prevalence": n_pos / len(score)}

    groups = m.TieGroups(score)
    pos, neg = groups.counts(positive)
    auc, delong_low, delong_high = m.delong_auc(positive, score)
    bootstrap = m.patient_bootstrap(groups, positive, test["PtID"].to_numpy()[mask])
    youden = m.youden_threshold(pos, neg, groups.thresholds)
    row.update({
        "auc": auc, "auc_delong_low": delong_low, "auc_delong_high": delong_high,
        "auc_bootstrap_low": np.nanpercentile(bootstrap["auc"], 2.5), "auc_bootstrap_high": np.nanpercentile(bootstrap["auc"], 97.5),
        "average_precision": m.average_precision_from_counts(pos, neg),
        "average_precision_bootstrap_low": np.nanpercentile(bootstrap["average_precision"], 2.5),
        "average_precision_bootstrap_high": np.nanpercentile(bootstrap["average_precision"], 97.5),
        "youden_sensitivity": (score[positive] >= youden).mean(), "youden_specificity": (score[~positive] < youden).mean(),
    })
    for goal in OPERATING_SENSITIVITIES:
        threshold = m.threshold_for_sensitivity(dev_score, dev_positive, goal)
        true_positives, false_positives = (score[positive] >= threshold).sum(), (score[~positive] >= threshold).sum()
        key = f"sens{round(100 * goal)}"
        row.update({
            f"{key}_threshold": threshold,
            f"{key}_sensitivity": true_positives / n_pos,
            f"{key}_specificity": 1 - false_positives / n_neg,
            f"{key}_precision": true_positives / (true_positives + false_positives) if true_positives + false_positives else np.nan,
            f"{key}_false_alarms_per_day": false_positives / test_days,
        })
    return row, bootstrap


def evaluate_all(results_dir, tables, models=MODELS, targets=TARGETS, views=VIEWS):
    """Metrics for every trained model, target and view, cached in `evaluation/`. Delete that folder after retraining.

    Returns the metrics (one row per model, target and view) and the bootstrap AUCs and APs keyed by
    (model, target, view).
    """
    evaluation_dir = results_dir / "evaluation"
    evaluation_dir.mkdir(exist_ok=True)
    rows, bootstraps = [], {}
    for model in models:
        for target in targets:
            for view in views:
                stem = evaluation_dir / f"{model}__{target}__{view}"
                if stem.with_suffix(".csv").exists():
                    row, bootstrap = pd.read_csv(stem.with_suffix(".csv")).iloc[0].to_dict(), dict(np.load(stem.with_suffix(".npz")))
                else:
                    row, bootstrap = evaluate(results_dir, tables, model, target, view)
                    if row is None:
                        continue
                    pd.DataFrame([row]).to_csv(stem.with_suffix(".csv"), index=False)
                    np.savez(stem.with_suffix(".npz"), **bootstrap)
                rows.append(row)
                bootstraps[(model, target, view)] = bootstrap
    return pd.DataFrame(rows), bootstraps


def _interval(value, low, high, scale=100):
    return f"{scale * value:.2f} ({scale * low:.2f}-{scale * high:.2f})" if pd.notna(value) else "-"


def results_table(metrics, view, targets=TARGETS, models=MODELS):
    """AUC and AP with patient-bootstrap CIs, and the 90 % development-threshold operating point on the test set."""
    indexed = metrics.set_index(["model", "target", "view"])
    rows = []
    for target in targets:
        for model in models:
            if (model, target, view) not in indexed.index:
                continue
            r = indexed.loc[(model, target, view)]
            rows.append({
                "target": target, "model": MODEL_LABELS[model],
                "prevalence": f"{100 * r['prevalence']:.2f}",
                "AUC (95% CI)": _interval(r["auc"], r["auc_bootstrap_low"], r["auc_bootstrap_high"]),
                "AP (95% CI)": _interval(r["average_precision"], r["average_precision_bootstrap_low"], r["average_precision_bootstrap_high"]),
                "sensitivity": f"{100 * r['sens90_sensitivity']:.1f}",
                "specificity": f"{100 * r['sens90_specificity']:.1f}",
                "precision": f"{100 * r['sens90_precision']:.1f}",
                "false positives per patient-day": f"{r['sens90_false_alarms_per_day']:.1f}",
            })
    return pd.DataFrame(rows).set_index(["target", "model"])


def operating_points(metrics, models=MODELS, view="not_low"):
    indexed = metrics.set_index(["model", "target", "view"])
    rows = []
    for target in TARGETS:
        for model in models:
            if (model, target, view) not in indexed.index:
                continue
            r = indexed.loc[(model, target, view)]
            for goal in OPERATING_SENSITIVITIES:
                key = f"sens{round(100 * goal)}"
                rows.append({
                    "target": target, "model": MODEL_LABELS[model], "dev sensitivity target": f"{round(100 * goal)}",
                    "test sensitivity": f"{100 * r[f'{key}_sensitivity']:.1f}",
                    "test specificity": f"{100 * r[f'{key}_specificity']:.1f}",
                    "test precision": f"{100 * r[f'{key}_precision']:.1f}",
                    "false positives per patient-day": f"{r[f'{key}_false_alarms_per_day']:.1f}",
                })
    return pd.DataFrame(rows).set_index(["target", "model", "dev sensitivity target"])


def dave_comparison(metrics):
    """Dave et al.'s published sensitivity and specificity next to both models on CITY (view `all`, test-set Youden
    threshold, as in their procedure)."""
    indexed = metrics.set_index(["model", "target", "view"])
    rows = []
    for target, (sensitivity, specificity) in DAVE_PUBLISHED.items():
        row = {"target": target, "Dave et al.: sensitivity": f"{sensitivity:.2f}", "Dave et al.: specificity": f"{specificity:.2f}"}
        for model in ["random_forest", "bilstm", "last_reading"]:
            if (model, target, "all") in indexed.index:
                r = indexed.loc[(model, target, "all")]
                row[f"{MODEL_LABELS[model]}: sensitivity"] = f"{100 * r['youden_sensitivity']:.2f}"
                row[f"{MODEL_LABELS[model]}: specificity"] = f"{100 * r['youden_specificity']:.2f}"
                row[f"{MODEL_LABELS[model]}: AUC"] = f"{100 * r['auc']:.2f}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("target")


def paired_differences(metrics, bootstraps, pairs=(("bilstm", "random_forest"), ("bilstm", "last_reading"), ("random_forest", "last_reading"))):
    """AUC and AP differences between two models on the same test readings, in percentage points."""
    indexed = metrics.set_index(["model", "target", "view"])
    rows = []
    for first, second in pairs:
        for target in TARGETS:
            for view in VIEWS:
                if (first, target, view) not in bootstraps or (second, target, view) not in bootstraps:
                    continue
                for metric, label in [("auc", "AUC"), ("average_precision", "AP")]:
                    low, high, share = m.paired_difference(bootstraps[(first, target, view)][metric], bootstraps[(second, target, view)][metric])
                    rows.append({
                        "comparison": f"{MODEL_LABELS[first]} - {MODEL_LABELS[second]}", "target": target, "view": view, "metric": label,
                        "difference": 100 * (indexed.loc[(first, target, view), metric] - indexed.loc[(second, target, view), metric]),
                        "95% CI low": 100 * low, "95% CI high": 100 * high,
                        "resamples where first is better (%)": 100 * share,
                    })
    return pd.DataFrame(rows).set_index(["comparison", "target", "view", "metric"]).round(2)
