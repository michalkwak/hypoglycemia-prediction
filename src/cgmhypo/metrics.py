"""Discrimination metrics for binary risk scores, with participant-level bootstrap.

Scores are grouped by unique value (TieGroups), so weighted ROC and precision-recall quantities become cumulative
sums. That makes 1,000 bootstrap resamples of millions of readings fast: a resample only changes the weights.
A sample is predicted positive when its score is at least the threshold.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import settings

N_BOOTSTRAP = 1000


def delong_auc(positive, score):
    """AUC and 95 % CI from the DeLong variance (fast algorithm of Sun and Xu, 2014), as in pROC."""
    pos, neg = score[positive], score[~positive]
    m, n = len(pos), len(neg)
    ranks = rankdata(np.concatenate([pos, neg]))
    v01 = (ranks[:m] - rankdata(pos)) / n
    v10 = 1 - (ranks[m:] - rankdata(neg)) / m
    auc = v01.mean()
    se = np.sqrt(v01.var(ddof=1) / m + v10.var(ddof=1) / n)
    return auc, max(auc - 1.959964 * se, 0.0), min(auc + 1.959964 * se, 1.0)


class TieGroups:
    """Scores grouped by unique value in ascending order."""

    def __init__(self, score):
        self.thresholds, self.group = np.unique(score, return_inverse=True)

    def counts(self, positive, weights=None):
        """Weighted positives and negatives per unique score."""
        weights = np.ones(len(positive)) if weights is None else weights
        size = len(self.thresholds)
        return (np.bincount(self.group, weights=weights * positive, minlength=size),
                np.bincount(self.group, weights=weights * ~positive, minlength=size))


def auc_from_counts(pos, neg):
    negatives_below = np.cumsum(neg) - neg
    return (pos * (negatives_below + neg / 2)).sum() / (pos.sum() * neg.sum())


def average_precision_from_counts(pos, neg):
    """Step-wise average precision over distinct thresholds, as scikit-learn's average_precision_score."""
    true_positives, false_positives = np.cumsum(pos[::-1]), np.cumsum(neg[::-1])
    precision = true_positives / np.maximum(true_positives + false_positives, 1e-12)
    return (precision * pos[::-1]).sum() / pos.sum()


def operating_point(pos, neg, thresholds, target_sensitivity):
    """Specificity, sensitivity and threshold at the highest threshold whose sensitivity reaches the target."""
    positives_at_or_above = np.cumsum(pos[::-1])[::-1]
    k = np.flatnonzero(positives_at_or_above >= target_sensitivity * pos.sum() - 1e-9).max()
    return neg[:k].sum() / neg.sum(), positives_at_or_above[k] / pos.sum(), thresholds[k]


def threshold_for_sensitivity(score, positive, target_sensitivity):
    groups = TieGroups(score)
    return operating_point(*groups.counts(positive), groups.thresholds, target_sensitivity)[2]


def youden_threshold(pos, neg, thresholds):
    """Threshold that maximises sensitivity + specificity."""
    sensitivity = np.cumsum(pos[::-1])[::-1] / pos.sum()
    false_positive_rate = np.cumsum(neg[::-1])[::-1] / neg.sum()
    return thresholds[np.argmax(sensitivity - false_positive_rate)]


def patient_bootstrap(groups, positive, patients, target_sensitivity=None, n_resamples=None, seed=None):
    """AUC, AP and (if a target sensitivity is given) specificity per resample of participants.

    Every call draws the same participant resamples, so differences between models scored on the same rows are
    paired. Resamples without positives or negatives are NaN. `n_resamples` defaults to the module's N_BOOTSTRAP,
    which smoke tests lower.
    """
    n_resamples = n_resamples or N_BOOTSTRAP
    codes, unique_patients = pd.factorize(patients)
    n = len(unique_patients)
    rng = np.random.default_rng(settings.seed(seed))
    results = {name: np.full(n_resamples, np.nan) for name in ["auc", "average_precision", "specificity"]}
    for b in range(n_resamples):
        weights = np.bincount(rng.integers(0, n, n), minlength=n)[codes].astype(float)
        pos, neg = groups.counts(positive, weights)
        if pos.sum() == 0 or neg.sum() == 0:
            continue
        results["auc"][b] = auc_from_counts(pos, neg)
        results["average_precision"][b] = average_precision_from_counts(pos, neg)
        if target_sensitivity is not None:
            results["specificity"][b] = operating_point(pos, neg, groups.thresholds, target_sensitivity)[0]
    if target_sensitivity is None:
        del results["specificity"]
    return results


def precision_at(score, positive, threshold):
    """Sensitivity, precision and number of false positives at a threshold."""
    true_positives, false_positives = (score[positive] >= threshold).sum(), (score[~positive] >= threshold).sum()
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else np.nan
    return true_positives / positive.sum(), precision, false_positives


def paired_difference(first, second):
    """95 % percentile CI of the paired bootstrap difference and the share of resamples where `first` is higher."""
    difference = first - second
    difference = difference[np.isfinite(difference)]
    low, high = np.percentile(difference, [2.5, 97.5])
    return low, high, (difference > 0).mean()
