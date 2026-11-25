"""Dave et al. (2021) features, computed from the 4 h of readings up to the prediction time.

- `glucose`: the reading at the prediction time t.
- `diff_10`: glucose(t) - glucose(t - 10 min).
- `sd_2hr`, `sd_4hr`: SDs of the last 24 and 48 readings, with n - 1 in the denominator as in R.
- `pos`: the sum of all increases between adjacent readings in the last 2 h.
- `max_pos`: the largest increase between adjacent readings in the last 2 h, or 0 if glucose only fell.
- `max_neg`: the largest decrease, stored as a negative number, or 0 if glucose only rose.
- `hour` (0-23) and `day` (day of week, 0-6).

CITY dates are shifted for anonymity. Clinic HbA1c tests fall Wednesday to Sunday and almost never on Monday or
Tuesday, so the shift keeps the weekly cycle and only renames the days. `day` still carries weekday information.
"""
import numpy as np
import pandas as pd

DAVE_FEATURES = ["hour", "sd_2hr", "day", "glucose", "diff_10", "sd_4hr", "max_neg", "pos", "max_pos"]   # VIP order
CHUNK_SIZE = 500_000


def _glucose_features(window):
    last_2h = window[:, -24:]
    steps = np.diff(last_2h, axis=1)
    return pd.DataFrame({
        "glucose": window[:, -1],
        "diff_10": window[:, -1] - window[:, -3],
        "sd_2hr": last_2h.std(axis=1, ddof=1),
        "sd_4hr": window.std(axis=1, ddof=1),
        "pos": np.clip(steps, 0, None).sum(axis=1),
        "max_pos": np.clip(steps.max(axis=1), 0, None),
        "max_neg": np.clip(steps.min(axis=1), None, 0),
    })


def dave_features(readings, ends):
    """The nine VIP-selected features for every prediction time, in DAVE_FEATURES order, as float32."""
    offsets = np.arange(-47, 1)   # the last 4 h: 48 readings ending at the prediction time
    features = pd.concat(
        [_glucose_features(readings.window(ends[i:i + CHUNK_SIZE], offsets)) for i in range(0, len(ends), CHUNK_SIZE)],
        ignore_index=True,
    )
    prediction_times = pd.DatetimeIndex(readings.times[ends])
    features["hour"] = prediction_times.hour
    features["day"] = prediction_times.dayofweek
    return features[DAVE_FEATURES].astype(np.float32)


SLOPE_READINGS = 4   # 15 min


def recent_slope(readings, ends):
    """Least-squares slope (mg/dL per min) of the last SLOPE_READINGS readings, assuming 5-min spacing."""
    x = 5.0 * (np.arange(SLOPE_READINGS) - (SLOPE_READINGS - 1) / 2)
    window = readings.window(ends, np.arange(-(SLOPE_READINGS - 1), 1)).astype(float)
    return window @ x / (x @ x)
