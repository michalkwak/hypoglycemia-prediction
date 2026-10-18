"""Replaying risk scores as a real-time hypoglycaemia alarm.

- An alarm can fire only while the current reading is at least 70 mg/dL.
- Alarm rules: `consecutive` readings above the threshold are needed before alarming, and after an alarm no new alarm
  fires for `snooze_minutes`.
- An episode is detected if an alarm fired 5-30 min before its onset. Lead time is measured from the first such alarm.
- An alarm is true if a reading below 70 follows within 30 min. Otherwise it is false. A false alarm is a near miss if
  glucose fell to 80 mg/dL or lower within 30 min, or below 70 within 30-60 min.
"""
import numpy as np
import pandas as pd

from .series import HYPO_MG_DL, STEP_MINUTES

NEAR_MISS_MG_DL = 80
ALARM_LEAD_STEPS = 6   # an episode is detected if an alarm fired 5-30 min before its onset
ALARM_RULES = {
    "every_reading": {"consecutive": 1, "snooze_minutes": 0},
    "snooze_30": {"consecutive": 1, "snooze_minutes": 30},
    "2_in_a_row_snooze_30": {"consecutive": 2, "snooze_minutes": 30},
    "3_in_a_row_snooze_30": {"consecutive": 3, "snooze_minutes": 30},
}


def alarm_setup(table, all_minutes, onsets, true_alarm):
    """Everything the replay needs for one set of participants.

    `table` holds one row per prediction time with PtID, end_index, glucose, min_next_30 and low_30_60, grouped by
    participant and in time order. `all_minutes` is the time of every reading, `onsets` the reading indices of the
    episodes, and `true_alarm` whether a reading below 70 follows within 30 min.
    """
    row_ends = table["end_index"].to_numpy()
    codes = pd.factorize(table["PtID"])[0]
    return {
        "ends": row_ends,
        "codes": codes,
        "minutes": all_minutes[row_ends],
        "all_minutes": all_minutes,
        "run_start": np.r_[True, (row_ends[1:] != row_ends[:-1] + 1) | (codes[1:] != codes[:-1])],
        "eligible": table["glucose"].to_numpy() >= HYPO_MG_DL,
        "true_alarm": true_alarm,
        "near_miss": ~true_alarm & ((table["min_next_30"].to_numpy() <= NEAR_MISS_MG_DL) | table["low_30_60"].to_numpy()),
        "onsets": onsets,
        "days": len(table) * STEP_MINUTES / 1440,
    }


def consecutive_counts(condition, run_start):
    """Length of the run of True values ending at each row, restarting at every new run of consecutive readings."""
    index = np.arange(len(condition))
    reset = np.where(~condition, index, np.where(run_start, index - 1, -1))
    return np.where(condition, index - np.maximum.accumulate(reset), 0)


def fire_alarms(score, threshold, setup, consecutive, snooze_minutes):
    """Rows at which an alarm fires."""
    condition = setup["eligible"] & (score >= threshold)
    candidates = np.flatnonzero(consecutive_counts(condition, setup["run_start"]) >= consecutive)
    if snooze_minutes == 0 or len(candidates) == 0:
        return candidates
    fired, last_minute, last_code = [], -np.inf, -1
    for row, minute, code in zip(candidates.tolist(), setup["minutes"][candidates].tolist(), setup["codes"][candidates].tolist()):
        if code != last_code or minute - last_minute >= snooze_minutes - STEP_MINUTES / 2:   # tolerate sensor-clock jitter
            fired.append(row)
            last_minute, last_code = minute, code
    return np.array(fired, dtype=int)


def alarm_outcomes(fired, setup):
    onsets = setup["onsets"]
    fired_readings = setup["ends"][fired]   # sorted
    first = np.searchsorted(fired_readings, onsets - ALARM_LEAD_STEPS)
    has_alarm = first < len(fired_readings)
    first_reading = fired_readings[np.minimum(first, max(len(fired_readings) - 1, 0))] if len(fired_readings) else np.zeros_like(onsets)
    detected = has_alarm & (first_reading < onsets)
    lead = setup["all_minutes"][onsets[detected]] - setup["all_minutes"][first_reading[detected]]
    true_alarms = setup["true_alarm"][fired]
    false_alarms = len(fired) - true_alarms.sum()
    return {
        "episodes": len(onsets),
        "episode_sensitivity": detected.mean() if len(onsets) else np.nan,
        "detected_15_min_ahead": (lead >= 15 - STEP_MINUTES / 2).sum() / len(onsets) if len(onsets) else np.nan,
        "median_lead_minutes": np.median(lead) if len(lead) else np.nan,
        "alarms_per_day": len(fired) / setup["days"],
        "false_alarms_per_day": false_alarms / setup["days"],
        "alarm_precision": true_alarms.mean() if len(fired) else np.nan,
        "near_miss_share": setup["near_miss"][fired].sum() / false_alarms if false_alarms else np.nan,
    }


def choose_alarm_threshold(score, setup, rule, target_sensitivity):
    """Highest threshold that detects at least `target_sensitivity` of the episodes, by binary search over the
    distinct scores (detection falls as the threshold rises). Also returns whether the target was reached."""
    candidates = np.unique(score[setup["eligible"]])

    def sensitivity(i):
        return alarm_outcomes(fire_alarms(score, candidates[i], setup, **rule), setup)["episode_sensitivity"]

    low, high = 0, len(candidates) - 1
    if sensitivity(low) < target_sensitivity:
        return candidates[low], False
    while low < high:
        middle = (low + high + 1) // 2
        if sensitivity(middle) >= target_sensitivity:
            low = middle
        else:
            high = middle - 1
    return candidates[low], True
