"""Each model's `within_0_30` scores replayed as a real-time alarm on the test participants.

For every model and alarm rule, the threshold is the highest one that detects at least 90 % of the development
participants' episodes, applied unchanged to the test participants. Every rule therefore aims at the same detection
rate, and the rules are compared on how many false alarms they cost. See cgmhypo.alarms for the definitions.
"""
import numpy as np
import pandas as pd

from ..alarms import ALARM_RULES, alarm_outcomes, alarm_setup, choose_alarm_threshold, fire_alarms
from .data import ALARM_TARGET
from .evaluation import MODEL_LABELS, MODELS, model_scores

EPISODE_TARGET_SENSITIVITY = 0.90
N_THRESHOLDS = 60   # thresholds on the test curves of false alarms against detection


def setups(data, tables):
    return {
        split: alarm_setup(
            tables[split], data.readings.minutes,
            onsets=data.episodes.loc[data.episodes["split"] == split, "reading_index"].to_numpy(),
            true_alarm=tables[split][f"{ALARM_TARGET}_class"].to_numpy() >= 1,
        )
        for split in ["dev", "test"]
    }


def run(data, results_dir, tables, models=MODELS, n_thresholds=N_THRESHOLDS):
    """Alarm outcomes at the development-set threshold, and test curves over a range of thresholds."""
    alarm_setups = setups(data, tables)
    results, curves = [], []
    for model in models:
        dev_score = model_scores(results_dir, tables, model, ALARM_TARGET, "dev")
        test_score = model_scores(results_dir, tables, model, ALARM_TARGET, "test")
        if dev_score is None:
            continue
        curve_thresholds = np.unique(np.quantile(dev_score[alarm_setups["dev"]["eligible"]], 1 - np.geomspace(0.5, 1e-4, n_thresholds)))
        for policy, rule in ALARM_RULES.items():
            threshold, reached = choose_alarm_threshold(dev_score, alarm_setups["dev"], rule, EPISODE_TARGET_SENSITIVITY)
            dev_outcome = alarm_outcomes(fire_alarms(dev_score, threshold, alarm_setups["dev"], **rule), alarm_setups["dev"])
            results.append({
                "model": MODEL_LABELS[model], "alarm rule": policy, "threshold": threshold,
                "dev episode sensitivity": dev_outcome["episode_sensitivity"], "target reached on dev": reached,
                **alarm_outcomes(fire_alarms(test_score, threshold, alarm_setups["test"], **rule), alarm_setups["test"]),
            })
            curves += [
                {"model": model, "policy": policy, "threshold": t,
                 **alarm_outcomes(fire_alarms(test_score, t, alarm_setups["test"], **rule), alarm_setups["test"])}
                for t in curve_thresholds
            ]
    return pd.DataFrame(results), pd.DataFrame(curves)


def summary(alarm_results):
    view = alarm_results.set_index(["model", "alarm rule"])
    every_reading = view.xs("every_reading", level="alarm rule")["false_alarms_per_day"]
    relative = [100 * value / every_reading[model] for (model, _), value in view["false_alarms_per_day"].items()]
    return pd.DataFrame({
        "test episodes": view["episodes"],
        "episodes detected (%)": (100 * view["episode_sensitivity"]).round(1),
        "detected >= 15 min ahead (%)": (100 * view["detected_15_min_ahead"]).round(1),
        "median lead (min)": view["median_lead_minutes"].round(1),
        "alarms per patient-day": view["alarms_per_day"].round(2),
        "false alarms per patient-day": view["false_alarms_per_day"].round(2),
        "alarm precision (%)": (100 * view["alarm_precision"]).round(1),
        "false alarms that were near misses (%)": (100 * view["near_miss_share"]).round(1),
        "false alarms vs. every_reading (%)": pd.Series(relative, index=view.index).round(1),
        "90% reached on dev": view["target reached on dev"],
    })
