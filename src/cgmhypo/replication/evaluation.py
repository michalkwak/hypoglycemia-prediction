"""Test-set metrics for the replication and the tables that compare them with Shao et al.

Each hypoglycaemia level is scored as follows:
- `mild`: positives are mild readings, scored with P(mild). This is the paper's "mild level", read as one-vs-rest.
- `severe`: positives are severe readings, scored with P(severe).
- `below_70`: positives are mild or severe readings, scored with P(mild) + P(severe).
The `last_reading` reference scores each sample with its negated last input glucose. It is not computed for `mild`,
because the middle class does not rank monotonically with glucose.

Each AUC has a DeLong CI (as in the paper) and a percentile CI from resampling test participants; every model and
level uses the same resamples. Specificity is reported at a fixed sensitivity, with the threshold set on the test set
(the paper's procedure) or on the development set (as a deployed model would have to).
"""
import numpy as np
import pandas as pd

from .. import metrics as m
from ..atomic import atomic_path
from ..published import SHAO_AUC, SHAO_SPECIFICITY
from ..series import HYPO_MG_DL, STEP_MINUTES
from .data import CLASS_NAMES, LEVELS, PAPER_RUN, REFERENCE, TARGET_SENSITIVITY


def evaluation_tables(data, results_dir, runs):
    """Development and test samples with each run's class probabilities as columns `<run>_p_<class>`."""
    tables = {}
    for split in ["dev", "test"]:
        table = data.samples.iloc[data.rows(split)][["PtID", "target_time", "last_glucose", "target_glucose", "label"]].reset_index(drop=True)
        for run_name in runs:
            probabilities = np.load(results_dir / run_name / f"probabilities_{split}.npy")
            for i, class_name in enumerate(CLASS_NAMES):
                table[f"{run_name}_p_{class_name}"] = probabilities[:, i]
        tables[split] = table
    return tables


def outcome_and_score(table, level, model_name):
    label = table["label"].to_numpy()
    positive = {"mild": label == 1, "severe": label == 2, "below_70": label >= 1}[level]
    if model_name == REFERENCE:
        return positive, -table["last_glucose"].to_numpy(dtype=float)
    p_mild = table[f"{model_name}_p_mild"].to_numpy(dtype=float)
    p_severe = table[f"{model_name}_p_severe"].to_numpy(dtype=float)
    return positive, {"mild": p_mild, "severe": p_severe, "below_70": p_mild + p_severe}[level]


def evaluate(tables, model_name, level):
    """One row of test metrics and the bootstrap AUCs for one model and level."""
    test, dev = tables["test"], tables["dev"]
    positive, score = outcome_and_score(test, level, model_name)
    row = {"model": model_name, "target": level, "positives": int(positive.sum()), "negatives": int((~positive).sum())}
    if positive.sum() < 2 or (~positive).sum() < 2:
        return row, np.full(m.N_BOOTSTRAP, np.nan)
    goal = TARGET_SENSITIVITY[level]
    groups = m.TieGroups(score)
    pos, neg = groups.counts(positive)
    auc, delong_low, delong_high = m.delong_auc(positive, score)
    specificity, sensitivity, _ = m.operating_point(pos, neg, groups.thresholds, goal)
    bootstrap = m.patient_bootstrap(groups, positive, test["PtID"].to_numpy(), target_sensitivity=goal)

    dev_positive, dev_score = outcome_and_score(dev, level, model_name)
    dev_threshold = m.threshold_for_sensitivity(dev_score, dev_positive, goal)
    auc_ci = np.nanpercentile(bootstrap["auc"], [2.5, 97.5])
    specificity_ci = np.nanpercentile(bootstrap["specificity"], [2.5, 97.5])
    row.update({
        "auc": auc, "auc_delong_low": delong_low, "auc_delong_high": delong_high,
        "auc_bootstrap_low": auc_ci[0], "auc_bootstrap_high": auc_ci[1],
        "target_sensitivity": goal,
        "test_threshold_sensitivity": sensitivity, "test_threshold_specificity": specificity,
        "test_threshold_specificity_bootstrap_low": specificity_ci[0], "test_threshold_specificity_bootstrap_high": specificity_ci[1],
        "dev_threshold_sensitivity": (score[positive] >= dev_threshold).mean(),
        "dev_threshold_specificity": (score[~positive] < dev_threshold).mean(),
        "bootstrap_resamples": int(np.isfinite(bootstrap["auc"]).sum()),
    })
    return row, bootstrap["auc"]


def model_metrics(tables, results_dir, model_name):
    """Test metrics and bootstrap AUCs for one model, cached in its folder. Delete the folder's
    test_metrics.csv to recompute them."""
    model_dir = results_dir / model_name
    model_dir.mkdir(exist_ok=True)
    metrics_path, bootstrap_path = model_dir / "test_metrics.csv", model_dir / "bootstrap_auc.npz"
    if metrics_path.exists() and bootstrap_path.exists():
        return pd.read_csv(metrics_path), dict(np.load(bootstrap_path))
    levels = [level for level in LEVELS if not (model_name == REFERENCE and level == "mild")]
    results = {level: evaluate(tables, model_name, level) for level in levels}
    table = pd.DataFrame([row for row, _ in results.values()])
    bootstrap = {level: aucs for level, (_, aucs) in results.items()}
    with atomic_path(metrics_path) as partial:
        table.to_csv(partial, index=False)
    with atomic_path(bootstrap_path) as partial:
        np.savez(partial, **bootstrap)
    return table, bootstrap


def _interval(value, low, high):
    return f"{value:.2f} ({low:.2f}-{high:.2f})" if pd.notna(value) else "-"


def auc_comparison(metrics, models):
    """AUC (%) for mild and severe hypoglycaemia next to Shao et al.'s."""
    rows = [
        {
            "source": source,
            "AUC mild, DeLong 95% CI": _interval(row["mild"], row["mild_low"], row["mild_high"]),
            "AUC severe, DeLong 95% CI": _interval(row["severe"], row["severe_low"], row["severe_high"]),
            "AUC mild, patient-bootstrap 95% CI": "-",
            "AUC severe, patient-bootstrap 95% CI": "-",
        }
        for source, row in SHAO_AUC.set_index("source").iterrows()
    ]
    indexed = metrics.set_index(["model", "target"])
    for model_name in models:
        row = {"source": f"This study: CITY test set, {model_name}"}
        for level in ["mild", "severe"]:
            if (model_name, level) not in indexed.index:
                row[f"AUC {level}, DeLong 95% CI"] = row[f"AUC {level}, patient-bootstrap 95% CI"] = "-"
                continue
            r = indexed.loc[(model_name, level)]
            row[f"AUC {level}, DeLong 95% CI"] = _interval(100 * r["auc"], 100 * r["auc_delong_low"], 100 * r["auc_delong_high"])
            row[f"AUC {level}, patient-bootstrap 95% CI"] = _interval(100 * r["auc"], 100 * r["auc_bootstrap_low"], 100 * r["auc_bootstrap_high"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("source")


def paired_differences(metrics, bootstrap_aucs, models):
    """Each model's AUC minus that of the paper's run, in percentage points, with paired bootstrap CIs."""
    indexed = metrics.set_index(["model", "target"])
    rows = []
    for model_name in models:
        if model_name == PAPER_RUN:
            continue
        for level in LEVELS:
            if level not in bootstrap_aucs[model_name] or pd.isna(indexed.loc[(model_name, level), "auc"]):
                continue
            low, high, share = m.paired_difference(bootstrap_aucs[model_name][level], bootstrap_aucs[PAPER_RUN][level])
            rows.append({
                "model": model_name, "target": level,
                "AUC difference": 100 * (indexed.loc[(model_name, level), "auc"] - indexed.loc[(PAPER_RUN, level), "auc"]),
                "95% CI low": 100 * low, "95% CI high": 100 * high,
                "resamples with higher AUC (%)": 100 * share,
            })
    return pd.DataFrame(rows).set_index(["model", "target"]).round(2)


def specificity_comparison(metrics, models):
    """Specificity at Shao et al.'s fixed sensitivities, with test-set and development-set thresholds."""
    indexed = metrics.set_index(["model", "target"])
    rows = [{
        "source": "Shao et al.: validation set, all (US)",
        **{f"{level}: sensitivity": f"{SHAO_SPECIFICITY[level][1]:.2f}" for level in ["mild", "severe"]},
        **{f"{level}: specificity": f"{SHAO_SPECIFICITY[level][0]:.2f}" for level in ["mild", "severe"]},
    }]
    for model_name in models:
        row = {"source": f"This study: CITY test set, {model_name}"}
        for level in ["mild", "severe"]:
            if (model_name, level) not in indexed.index:
                continue
            r = indexed.loc[(model_name, level)]
            row[f"{level}: sensitivity"] = f"{100 * r['test_threshold_sensitivity']:.2f}"
            row[f"{level}: specificity"] = _interval(
                100 * r["test_threshold_specificity"], 100 * r["test_threshold_specificity_bootstrap_low"], 100 * r["test_threshold_specificity_bootstrap_high"]
            )
            row[f"{level}: sensitivity, dev threshold"] = f"{100 * r['dev_threshold_sensitivity']:.2f}"
            row[f"{level}: specificity, dev threshold"] = f"{100 * r['dev_threshold_specificity']:.2f}"
        rows.append(row)
    table = pd.DataFrame(rows).set_index("source")
    return table[[c for level in ["mild", "severe"] for c in table.columns if c.startswith(level)]].fillna("-")


def _view_mask(table, view):
    return (table["last_glucose"] >= HYPO_MG_DL).to_numpy() if view == "not_low" else np.ones(len(table), dtype=bool)


def precision_table(tables, models):
    """Prevalence, AP, precision at the fixed sensitivity and false positives per patient-day.

    View `all` uses every test reading, as in the paper. View `not_low` keeps readings whose last input reading is at
    least 70 mg/dL, leaving out the easy cases where glucose is already low.
    """
    test, dev = tables["test"], tables["dev"]
    test_days = len(test) * STEP_MINUTES / 1440
    rows = []
    for model_name in models:
        for level in LEVELS:
            if model_name == REFERENCE and level == "mild":
                continue
            for view in ["all", "not_low"]:
                mask, dev_mask = _view_mask(test, view), _view_mask(dev, view)
                positive, score = (values[mask] for values in outcome_and_score(test, level, model_name))
                dev_positive, dev_score = (values[dev_mask] for values in outcome_and_score(dev, level, model_name))
                if positive.sum() < 2 or dev_positive.sum() < 2:
                    continue
                goal = TARGET_SENSITIVITY[level]
                groups = m.TieGroups(score)
                pos, neg = groups.counts(positive)
                test_threshold = m.operating_point(pos, neg, groups.thresholds, goal)[2]
                dev_threshold = m.threshold_for_sensitivity(dev_score, dev_positive, goal)
                _, test_threshold_precision, _ = m.precision_at(score, positive, test_threshold)
                dev_sensitivity, dev_threshold_precision, false_positives = m.precision_at(score, positive, dev_threshold)
                rows.append({
                    "model": model_name, "target": level, "view": view,
                    "prevalence (%)": 100 * positive.mean(),
                    "AP (%)": 100 * m.average_precision_from_counts(pos, neg),
                    "target sensitivity (%)": 100 * goal,
                    "precision, test threshold (%)": 100 * test_threshold_precision,
                    "sensitivity, dev threshold (%)": 100 * dev_sensitivity,
                    "precision, dev threshold (%)": 100 * dev_threshold_precision,
                    "false positives per patient-day, dev threshold": false_positives / test_days,
                })
    return pd.DataFrame(rows).set_index(["model", "target", "view"]).round(2)
