"""Each model's `within_0_30` scores replayed as a real-time alarm on the test participants.

For every model and alarm rule, the threshold is the highest one that detects at least 90 % of the development
participants' episodes, applied unchanged to the test participants. Every rule therefore aims at the same detection
rate, and the rules are compared on how many false alarms they cost. See cgmhypo.alarms for the definitions.

Early detection: the 5-30 min criterion above can be met by alarms only 5-10 min ahead, which favours late, precise
alarms. `run_early` therefore sets each threshold for a share of development episodes detected at least 15 min
ahead (an alarm 15-30 min before onset) and compares the false alarms this costs. The targets and rules were fixed
before these results were seen. The primary comparison was first fixed at 70 % under `snooze_30`, but no model can
reach 70 % under a 30-min snooze: alarms then come at most every 30 min, and whether one lands 15-30 min before onset
depends on when the first one fired, which caps early detection at about two thirds of episodes (67 % on the
development set, reached by every model only at its lowest threshold). The primary comparison was therefore moved to
`every_reading`, where every model reaches every target. Rows whose target was not reached on the development set
are reported as not reached.

Uncertainty: 95 % percentile intervals from resampling test participants (the same resamples for every model and
rule, so differences between models are paired).
"""
import numpy as np
import pandas as pd

from .. import metrics
from ..alarms import ALARM_RULES, alarm_bootstrap, alarm_outcomes, alarm_setup, choose_alarm_threshold, fire_alarms
from .data import ALARM_TARGET
from .evaluation import MODEL_LABELS, model_scores

EPISODE_TARGET_SENSITIVITY = 0.90
N_THRESHOLDS = 60   # thresholds on the test curves of false alarms against detection
ALARM_MODELS = ["bilstm", "random_forest", "random_forest_raw", "xgboost", "logistic", "slope_extrapolation", "last_reading"]
CI_METRICS = ["episode_sensitivity", "detected_15_min_ahead", "median_lead_minutes", "false_alarms_per_day", "alarm_precision"]
PAIRED_RULE = "snooze_30"
EARLY_TARGETS = [0.5, 0.7, 0.9]
EARLY_PRIMARY = (0.7, "every_reading")   # early-detection target and rule of the paired comparisons (see above)
ALARM_PAIRS = [("random_forest", "bilstm"), ("random_forest_raw", "bilstm"), ("random_forest", "random_forest_raw"),
               ("random_forest", "slope_extrapolation"), ("slope_extrapolation", "last_reading")]


def setups(data, tables):
    result = {}
    for split in ["dev", "test"]:
        onsets = data.episodes.loc[data.episodes["split"] == split, "reading_index"].to_numpy()
        result[split] = alarm_setup(
            tables[split], data.readings.minutes, onsets=onsets, onset_patients=data.readings.patient[onsets],
            true_alarm=tables[split][f"{ALARM_TARGET}_class"].to_numpy() >= 1,
        )
    return result


def run(data, results_dir, tables, models=ALARM_MODELS, n_thresholds=N_THRESHOLDS):
    """Alarm outcomes at the development-set threshold with bootstrap intervals, test curves over a range of
    thresholds, and the bootstrap resamples keyed by (model, rule)."""
    alarm_setups = setups(data, tables)
    results, curves, bootstraps = [], [], {}
    for model in models:
        dev_score = model_scores(results_dir, tables, model, ALARM_TARGET, "dev")
        test_score = model_scores(results_dir, tables, model, ALARM_TARGET, "test")
        if dev_score is None:
            continue
        curve_thresholds = np.unique(np.quantile(dev_score[alarm_setups["dev"]["eligible"]], 1 - np.geomspace(0.5, 1e-4, n_thresholds)))
        for policy, rule in ALARM_RULES.items():
            threshold, reached = choose_alarm_threshold(dev_score, alarm_setups["dev"], rule, EPISODE_TARGET_SENSITIVITY)
            dev_outcome = alarm_outcomes(fire_alarms(dev_score, threshold, alarm_setups["dev"], **rule), alarm_setups["dev"])
            fired = fire_alarms(test_score, threshold, alarm_setups["test"], **rule)
            bootstrap = alarm_bootstrap(fired, alarm_setups["test"], metrics.N_BOOTSTRAP)
            bootstraps[(model, policy)] = bootstrap
            results.append({
                "model": MODEL_LABELS[model], "alarm rule": policy, "threshold": threshold,
                "dev episode sensitivity": dev_outcome["episode_sensitivity"], "target reached on dev": reached,
                **alarm_outcomes(fired, alarm_setups["test"]),
                **{f"{name}_low": bootstrap[name].quantile(0.025) for name in CI_METRICS},
                **{f"{name}_high": bootstrap[name].quantile(0.975) for name in CI_METRICS},
            })
            curves += [
                {"model": model, "policy": policy, "threshold": t,
                 **alarm_outcomes(fire_alarms(test_score, t, alarm_setups["test"], **rule), alarm_setups["test"])}
                for t in curve_thresholds
            ]
    return pd.DataFrame(results), pd.DataFrame(curves), bootstraps


def _interval(value, low, high, scale=1, digits=1):
    return f"{scale * value:.{digits}f} ({scale * low:.{digits}f}-{scale * high:.{digits}f})"


def summary(alarm_results):
    view = alarm_results.set_index(["model", "alarm rule"])
    every_reading = view.xs("every_reading", level="alarm rule")["false_alarms_per_day"]
    relative = [100 * value / every_reading[model] for (model, _), value in view["false_alarms_per_day"].items()]

    def with_ci(name, scale=1, digits=1):
        return [_interval(r[name], r[f"{name}_low"], r[f"{name}_high"], scale, digits) for _, r in view.iterrows()]

    return pd.DataFrame({
        "test episodes": view["episodes"],
        "episodes detected (%)": with_ci("episode_sensitivity", 100),
        "detected >= 15 min ahead (%)": with_ci("detected_15_min_ahead", 100),
        "median lead (min)": with_ci("median_lead_minutes"),
        "alarms per patient-day": view["alarms_per_day"].round(2),
        "false alarms per patient-day": with_ci("false_alarms_per_day", digits=2),
        "alarm precision (%)": with_ci("alarm_precision", 100),
        "false alarms that were near misses (%)": (100 * view["near_miss_share"]).round(1),
        "false alarms vs. every_reading (%)": pd.Series(relative, index=view.index).round(1),
        "90% reached on dev": view["target reached on dev"],
    }, index=view.index)


def paired_alarm_differences(alarm_results, bootstraps, rule=PAIRED_RULE, pairs=ALARM_PAIRS):
    """Differences in false alarms per patient-day and episode detection between two models under one rule."""
    view = alarm_results.set_index(["model", "alarm rule"])
    rows = []
    for first, second in pairs:
        if (first, rule) not in bootstraps or (second, rule) not in bootstraps:
            continue
        for name, scale in [("false_alarms_per_day", 1), ("episode_sensitivity", 100), ("detected_15_min_ahead", 100)]:
            low, high, share = metrics.paired_difference(bootstraps[(first, rule)][name].to_numpy(), bootstraps[(second, rule)][name].to_numpy())
            rows.append({
                "comparison": f"{MODEL_LABELS[first]} - {MODEL_LABELS[second]}", "alarm rule": rule, "metric": name,
                "difference": scale * (view.loc[(MODEL_LABELS[first], rule), name] - view.loc[(MODEL_LABELS[second], rule), name]),
                "95% CI low": scale * low, "95% CI high": scale * high, "resamples where first is higher (%)": 100 * share,
            })
    return pd.DataFrame(rows).set_index(["comparison", "alarm rule", "metric"]).round(3)


def run_early(data, results_dir, tables, models=ALARM_MODELS, targets=EARLY_TARGETS):
    """Alarm outcomes at thresholds set on the development participants for a share of episodes detected at least
    15 min ahead, with bootstrap intervals, and the bootstrap resamples keyed by (model, rule, target)."""
    alarm_setups = setups(data, tables)
    results, bootstraps = [], {}
    for model in models:
        dev_score = model_scores(results_dir, tables, model, ALARM_TARGET, "dev")
        test_score = model_scores(results_dir, tables, model, ALARM_TARGET, "test")
        if dev_score is None:
            continue
        for policy, rule in ALARM_RULES.items():
            for target in targets:
                threshold, reached = choose_alarm_threshold(dev_score, alarm_setups["dev"], rule, target, metric="detected_15_min_ahead")
                dev_outcome = alarm_outcomes(fire_alarms(dev_score, threshold, alarm_setups["dev"], **rule), alarm_setups["dev"])
                fired = fire_alarms(test_score, threshold, alarm_setups["test"], **rule)
                bootstrap = alarm_bootstrap(fired, alarm_setups["test"], metrics.N_BOOTSTRAP)
                bootstraps[(model, policy, target)] = bootstrap
                results.append({
                    "early detection target": target, "model": MODEL_LABELS[model], "alarm rule": policy, "threshold": threshold,
                    "dev detected >= 15 min ahead": dev_outcome["detected_15_min_ahead"], "target reached on dev": reached,
                    **alarm_outcomes(fired, alarm_setups["test"]),
                    **{f"{name}_low": bootstrap[name].quantile(0.025) for name in CI_METRICS},
                    **{f"{name}_high": bootstrap[name].quantile(0.975) for name in CI_METRICS},
                })
    return pd.DataFrame(results), bootstraps


def early_summary(early_results):
    view = early_results.set_index(["early detection target", "model", "alarm rule"])

    def with_ci(name, scale=1, digits=1):
        return [_interval(r[name], r[f"{name}_low"], r[f"{name}_high"], scale, digits) for _, r in view.iterrows()]

    summary = pd.DataFrame({
        "dev detected >= 15 min ahead (%)": (100 * view["dev detected >= 15 min ahead"]).round(1),
        "detected >= 15 min ahead (%)": with_ci("detected_15_min_ahead", 100),
        "episodes detected 5-30 min (%)": with_ci("episode_sensitivity", 100),
        "median lead (min)": with_ci("median_lead_minutes"),
        "false alarms per patient-day": with_ci("false_alarms_per_day", digits=2),
        "alarm precision (%)": with_ci("alarm_precision", 100),
        "target reached on dev": view["target reached on dev"],
    }, index=view.index)
    summary.loc[~view["target reached on dev"].astype(bool), summary.columns[1:-1]] = "not reached"
    return summary


def paired_early_differences(early_results, bootstraps, primary=EARLY_PRIMARY, pairs=ALARM_PAIRS):
    """Differences in false alarms per patient-day, alarm precision and early detection between two models at the
    primary early-detection target and rule."""
    target, rule = primary
    view = early_results.set_index(["early detection target", "model", "alarm rule"])
    rows = []
    for first, second in pairs:
        if (first, rule, target) not in bootstraps or (second, rule, target) not in bootstraps:
            continue
        if not (view.loc[(target, MODEL_LABELS[first], rule), "target reached on dev"] and view.loc[(target, MODEL_LABELS[second], rule), "target reached on dev"]):
            continue
        for name, scale in [("false_alarms_per_day", 1), ("alarm_precision", 100), ("detected_15_min_ahead", 100)]:
            low, high, share = metrics.paired_difference(bootstraps[(first, rule, target)][name].to_numpy(),
                                                         bootstraps[(second, rule, target)][name].to_numpy())
            rows.append({
                "comparison": f"{MODEL_LABELS[first]} - {MODEL_LABELS[second]}", "early detection target": target,
                "alarm rule": rule, "metric": name,
                "difference": scale * (view.loc[(target, MODEL_LABELS[first], rule), name] - view.loc[(target, MODEL_LABELS[second], rule), name]),
                "95% CI low": scale * low, "95% CI high": scale * high, "resamples where first is higher (%)": 100 * share,
            })
    return pd.DataFrame(rows).set_index(["comparison", "early detection target", "alarm rule", "metric"]).round(3)
