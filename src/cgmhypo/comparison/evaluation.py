"""Scoring models on the test participants, and the result tables.

Evaluation targets are the training targets (positive: any reading below 70 mg/dL in the window), plus
`severe_within_0_30`: a reading below 54 mg/dL in the next 30 min, ranked with each model's `within_0_30` score.

Views (subsets of test prediction times):
- `not_low` (primary): the current reading is at least 70 mg/dL.
- `all`: every prediction time.
- `night_not_low`: `not_low` between 23:00 and 06:00, Dave et al.'s night.

Thresholds for the operating points are set on the development participants for 80, 90 or 95 % sensitivity and
applied unchanged to the test participants. False positives per patient-day count every 5-min prediction, so they are
far more than the alarms a patient would hear; the alarm simulation gives that number. The Youden threshold is set on
the test set itself and is only used to compare with Dave et al.'s Table 3.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from .. import metrics as m, settings
from ..atomic import atomic_path
from ..published import DAVE_PUBLISHED
from ..series import HYPO_MG_DL, STEP_MINUTES
from .data import TARGETS
from .models import CORE_MODELS, FAMILY_LABELS, FEATURE_SETS, MODELS

MODEL_LABELS = {name: model.label for name, model in MODELS.items()}
EVALUATION_TARGETS = {**{name: (name, 1) for name in TARGETS}, "severe_within_0_30": ("within_0_30", 2)}   # model target, lowest positive class
VIEWS = ["not_low", "all"]
NIGHT_HOURS = (23, 6)   # 23:00-06:00
OPERATING_SENSITIVITIES = [0.80, 0.90, 0.95]
REFERENCES = {"last_reading", "slope_extrapolation"}


EVALUATION_COLUMNS = ["PtID", "end_index", "glucose", "slope", "hour", "min_next_30", "low_30_60", *[f"{name}_class" for name in TARGETS]]


def evaluation_tables(data):
    return {split: data.samples.iloc[data.rows(split)][EVALUATION_COLUMNS].reset_index(drop=True) for split in ["dev", "test"]}


def model_scores(results_dir, tables, model, target, split):
    """Risk score for 'below 70' (higher = riskier), aligned with tables[split]; None if the model is not trained.

    `target` may be an evaluation target; the score then comes from the model trained for its window.
    """
    target = EVALUATION_TARGETS.get(target, (target, 1))[0]
    table = tables[split]
    if model == "last_reading":
        return -table["glucose"].to_numpy(dtype=float)
    if model == "slope_extrapolation":
        _, first, last = TARGETS[target]
        glucose, slope = table["glucose"].to_numpy(dtype=float), table["slope"].to_numpy(dtype=float)
        return -np.minimum(glucose + slope * STEP_MINUTES * first, glucose + slope * STEP_MINUTES * last)
    path = results_dir / model / target / f"probabilities_{split}.npy"
    if not path.exists():
        return None
    probabilities = np.load(path).astype(float)
    return probabilities[:, 1] + probabilities[:, 2] if probabilities.ndim == 2 else probabilities


def positives(table, target):
    window, lowest_class = EVALUATION_TARGETS[target]
    return table[f"{window}_class"].to_numpy() >= lowest_class


def time_mask(table, view):
    """Monitoring time of a view: every prediction time, or only those at night for the night view."""
    if view.startswith("night"):
        hour = table["hour"].to_numpy()
        return (hour >= NIGHT_HOURS[0]) | (hour < NIGHT_HOURS[1])
    return np.ones(len(table), dtype=bool)


def view_mask(table, view):
    if view == "all":
        return np.ones(len(table), dtype=bool)
    return (table["glucose"] >= HYPO_MG_DL).to_numpy() & time_mask(table, view)


def evaluate(results_dir, tables, model, target, view):
    test, dev = tables["test"], tables["dev"]
    score, dev_score = model_scores(results_dir, tables, model, target, "test"), model_scores(results_dir, tables, model, target, "dev")
    if score is None:
        return None, None
    mask, dev_mask = view_mask(test, view), view_mask(dev, view)
    test_days = time_mask(test, view).sum() * STEP_MINUTES / 1440
    positive, dev_positive = positives(test, target)[mask], positives(dev, target)[dev_mask]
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


def _evaluate_and_cache(results_dir, tables, combos, seed, n_bootstrap):
    settings.SEED, m.N_BOOTSTRAP = seed, n_bootstrap   # worker processes start with the module defaults
    for model, target, view in combos:
        row, bootstrap = evaluate(results_dir, tables, model, target, view)
        if row is not None:
            stem = results_dir / "evaluation" / f"{model}__{target}__{view}"
            with atomic_path(stem.with_suffix(".npz")) as partial:
                np.savez(partial, **bootstrap)
            with atomic_path(stem.with_suffix(".csv")) as partial:   # last: marks the combination done
                pd.DataFrame([row]).to_csv(partial, index=False)


def evaluate_all(results_dir, tables, combos, n_jobs=8):
    """Metrics for (model, target, view) combinations, cached in `evaluation/`. Delete that folder after retraining.

    Missing combinations are scored in parallel, skipping models that are not trained. Returns the metrics (one row
    per combination) and the bootstrap AUCs and APs keyed by (model, target, view).
    """
    evaluation_dir = results_dir / "evaluation"
    evaluation_dir.mkdir(exist_ok=True)
    trained = [c for c in combos if model_scores(results_dir, tables, c[0], c[1], "dev") is not None]
    todo = [c for c in trained if not (evaluation_dir / f"{c[0]}__{c[1]}__{c[2]}.csv").exists()]
    if todo:
        print(f"Scoring {len(todo)} model x target x view combinations", flush=True)
        n_jobs = max(1, min(n_jobs, len(todo)))
        Parallel(n_jobs=n_jobs)(delayed(_evaluate_and_cache)(results_dir, tables, todo[i::n_jobs], settings.SEED, m.N_BOOTSTRAP) for i in range(n_jobs))
    rows, bootstraps = [], {}
    for model, target, view in trained:
        stem = evaluation_dir / f"{model}__{target}__{view}"
        rows.append(pd.read_csv(stem.with_suffix(".csv")).iloc[0].to_dict())
        bootstraps[(model, target, view)] = dict(np.load(stem.with_suffix(".npz")))
    return pd.DataFrame(rows), bootstraps


def _interval(value, low, high, scale=100):
    return f"{scale * value:.2f} ({scale * low:.2f}-{scale * high:.2f})" if pd.notna(value) else "-"


def results_table(metrics, view, targets=TARGETS, models=CORE_MODELS):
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


def evaluation_choices_table(metrics, models):
    """The same models under two evaluation choices: the label definition (within the next 30 min vs. exactly at
    30 min) and the view (`not_low` vs. `all`). AP depends on prevalence, so prevalence is shown for each column."""
    indexed = metrics.set_index(["model", "target", "view"])
    columns = [("within_0_30", "not_low"), ("within_0_30", "all"), ("at_30", "not_low"), ("at_30", "all")]
    rows = {}
    for model in models:
        row = {}
        for target, view in columns:
            if (model, target, view) in indexed.index:
                r = indexed.loc[(model, target, view)]
                row[f"{target}, {view}: AUC"] = f"{100 * r['auc']:.2f}"
                row[f"{target}, {view}: AP"] = f"{100 * r['average_precision']:.1f}"
        if row:
            rows[MODEL_LABELS[model]] = row
    table = pd.DataFrame(rows).T
    prevalence = {}
    for target, view in columns:
        present = [m for m in models if (m, target, view) in indexed.index]
        if present:
            prevalence[f"{target}, {view}: AUC"] = ""
            prevalence[f"{target}, {view}: AP"] = f"{100 * indexed.loc[(present[0], target, view), 'prevalence']:.2f}"
    table.loc["prevalence (%)"] = pd.Series(prevalence)
    return table.fillna("-")


def model_grid(metrics, target, view, metric="auc"):
    """One metric with patient-bootstrap CIs as a grid: model family (rows) x input representation (columns),
    with the references below."""
    indexed = metrics.set_index(["model", "target", "view"])
    grid = pd.DataFrame("-", index=[*FAMILY_LABELS.values(), "Slope extrapolation", "Last reading"], columns=list(FEATURE_SETS.values()))
    for name, model in MODELS.items():
        if (name, target, view) not in indexed.index:
            continue
        r = indexed.loc[(name, target, view)]
        value = _interval(r[metric], r[f"{metric}_bootstrap_low"], r[f"{metric}_bootstrap_high"])
        if model.family == "reference":
            grid.loc[model.label, FEATURE_SETS["dave"]] = value
        else:
            grid.loc[FAMILY_LABELS[model.family], FEATURE_SETS[model.features]] = value
    grid.index.name = f"{target}, {view}, {'AUC' if metric == 'auc' else 'AP'} (95% CI)"
    return grid


def operating_points(metrics, models=CORE_MODELS, view="not_low"):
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


CORE_PAIRS = (("bilstm", "random_forest"), ("bilstm", "last_reading"), ("random_forest", "last_reading"))
PAPER_PAIRS = (
    ("bilstm", "random_forest_raw"),             # same inputs, different model family
    ("random_forest", "random_forest_raw"),      # same model family, engineered vs raw inputs
    ("random_forest_context", "random_forest"),  # value of the context factors
    ("bilstm", "random_forest_context"),         # (nearly) equal information
    ("xgboost", "random_forest"),
    ("bilstm", "xgboost"),                       # primary comparison C2 of docs/analysis_plan_paper.md
    ("random_forest", "slope_extrapolation"),    # learned model vs device-style extrapolation
    ("slope_extrapolation", "last_reading"),
)


def paired_differences(metrics, bootstraps, pairs=CORE_PAIRS + PAPER_PAIRS):
    """AUC and AP differences between two models on the same test readings, in percentage points."""
    indexed = metrics.set_index(["model", "target", "view"])
    rows = []
    for first, second in pairs:
        for target, view in sorted({(t, v) for (_, t, v) in bootstraps}):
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


def calibration_metrics(probability, positive):
    """Calibration of predicted probabilities of 'below 70' against the outcomes.

    - Brier score, and the Brier skill score against always predicting the prevalence.
    - Mean predicted probability against the observed rate (calibration in the large).
    - Calibration intercept and slope from a logistic regression of the outcome on the logit of the prediction
      (ideal: 0 and 1; a slope below 1 means predictions are too extreme).
    """
    p, y = np.clip(probability, 1e-6, 1 - 1e-6), positive
    brier, prevalence = np.mean((p - y) ** 2), y.mean()
    recalibration = LogisticRegression(C=np.inf).fit(np.log(p / (1 - p))[:, None], y)
    return {
        "Brier score": brier,
        "Brier skill score": 1 - brier / (prevalence * (1 - prevalence)),
        "mean predicted (%)": 100 * p.mean(), "observed (%)": 100 * prevalence,
        "calibration intercept": recalibration.intercept_[0], "calibration slope": recalibration.coef_[0, 0],
    }


def calibration_table(results_dir, tables, models, targets, views=("all", "not_low")):
    """Calibration (see calibration_metrics) of every probabilistic model on the test participants."""
    rows = []
    for model in models:
        if not MODELS[model].probabilistic:
            continue
        for target in targets:
            probability = model_scores(results_dir, tables, model, target, "test")
            if probability is None:
                continue
            for view in views:
                mask = view_mask(tables["test"], view)
                rows.append({"model": MODEL_LABELS[model], "target": target, "view": view,
                             **calibration_metrics(probability[mask], positives(tables["test"], target)[mask])})
    return pd.DataFrame(rows).set_index(["model", "target", "view"]).round(4)
