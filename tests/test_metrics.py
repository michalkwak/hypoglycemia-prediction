"""The custom metric code against scikit-learn and brute force."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from cgmhypo.metrics import (
    TieGroups, auc_from_counts, average_precision_from_counts, delong_auc, operating_point, paired_difference,
    patient_bootstrap, precision_at, threshold_for_sensitivity, youden_threshold,
)


@pytest.fixture(params=[0, 1, 2])
def scored(request):
    """Scores with many ties and an imbalanced outcome, as in hypoglycaemia prediction."""
    rng = np.random.default_rng(request.param)
    positive = rng.random(3000) < 0.08
    score = np.round(rng.normal(positive * 1.2, 1.0), 1)
    return score, positive


def test_auc_matches_sklearn(scored):
    score, positive = scored
    assert auc_from_counts(*TieGroups(score).counts(positive)) == pytest.approx(roc_auc_score(positive, score))


def test_average_precision_matches_sklearn(scored):
    score, positive = scored
    ap = average_precision_from_counts(*TieGroups(score).counts(positive))
    assert ap == pytest.approx(average_precision_score(positive, score))


def test_weighted_counts_match_sklearn(scored, rng):
    score, positive = scored
    weights = rng.integers(0, 3, len(score)).astype(float)
    pos, neg = TieGroups(score).counts(positive, weights)
    assert auc_from_counts(pos, neg) == pytest.approx(roc_auc_score(positive, score, sample_weight=weights))
    assert average_precision_from_counts(pos, neg) == pytest.approx(
        average_precision_score(positive, score, sample_weight=weights))


def test_delong_auc(scored):
    score, positive = scored
    auc, low, high = delong_auc(positive, score)
    assert auc == pytest.approx(roc_auc_score(positive, score))
    assert 0 <= low < auc < high <= 1


@pytest.mark.parametrize("target", [0.5, 0.8, 0.9, 1.0])
def test_operating_point_is_the_highest_threshold_reaching_the_target(scored, target):
    score, positive = scored
    groups = TieGroups(score)
    specificity, sensitivity, threshold = operating_point(*groups.counts(positive), groups.thresholds, target)

    flagged = score >= threshold
    assert sensitivity == pytest.approx(flagged[positive].mean())
    assert specificity == pytest.approx((~flagged[~positive]).mean())
    assert sensitivity >= target - 1e-9
    higher = groups.thresholds[groups.thresholds > threshold]
    if len(higher):
        assert (score[positive] >= higher[0]).mean() < target
    assert threshold_for_sensitivity(score, positive, target) == threshold


def test_youden_threshold_by_brute_force(scored):
    score, positive = scored
    groups = TieGroups(score)
    j = [(score[positive] >= t).mean() + (score[~positive] < t).mean() for t in groups.thresholds]
    assert youden_threshold(*groups.counts(positive), groups.thresholds) == groups.thresholds[int(np.argmax(j))]


def test_precision_at():
    score = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    positive = np.array([True, False, True, True, False])
    sensitivity, precision, false_positives = precision_at(score, positive, 0.7)
    assert (sensitivity, precision, false_positives) == (pytest.approx(2 / 3), pytest.approx(2 / 3), 1)


def bootstrap_data(rng, n_patients=30, rows_per_patient=200):
    patients = np.repeat(np.arange(100, 100 + n_patients), rows_per_patient)
    positive = rng.random(len(patients)) < 0.1
    score = np.round(rng.normal(positive * 1.0, 1.0), 2)
    return score, positive, patients


def test_bootstrap_resamples_whole_participants(rng):
    score, positive, patients = bootstrap_data(rng)
    result = patient_bootstrap(TieGroups(score), positive, patients, target_sensitivity=0.8, n_resamples=5, seed=11)

    # Redraw the first resample by hand: each participant's rows weighted by how often they were drawn.
    codes, unique = pd.factorize(patients)
    draw = np.random.default_rng(11).integers(0, len(unique), len(unique))
    weights = np.bincount(draw, minlength=len(unique))[codes]
    assert result["auc"][0] == pytest.approx(roc_auc_score(positive, score, sample_weight=weights))
    assert result["average_precision"][0] == pytest.approx(
        average_precision_score(positive, score, sample_weight=weights))


def test_bootstrap_is_paired_across_models(rng):
    score, positive, patients = bootstrap_data(rng)
    other = score + rng.normal(0, 0.5, len(score))
    a = patient_bootstrap(TieGroups(score), positive, patients, n_resamples=20, seed=5)
    b = patient_bootstrap(TieGroups(score), positive, patients, n_resamples=20, seed=5)
    np.testing.assert_array_equal(a["auc"], b["auc"])
    assert "specificity" not in a
    # With the same resamples, the paired difference of a model with itself is exactly zero.
    c = patient_bootstrap(TieGroups(other), positive, patients, n_resamples=20, seed=5)
    assert paired_difference(a["auc"], b["auc"])[:2] == (0, 0)
    assert np.isfinite(c["auc"]).all()


def test_bootstrap_without_positives_is_nan():
    patients = np.repeat([1, 2], 50)
    positive = np.r_[np.zeros(50, bool), np.ones(50, bool)]   # participant 1 has only negatives
    score = np.linspace(0, 1, 100)
    result = patient_bootstrap(TieGroups(score), positive, patients, n_resamples=200, seed=0)
    one_participant = np.isnan(result["auc"])
    assert one_participant.any() and (~one_participant).any()


def test_paired_difference():
    first = np.array([0.80, 0.82, 0.81, np.nan, 0.85])
    second = np.array([0.79, 0.83, 0.80, 0.70, 0.80])
    low, high, share_higher = paired_difference(first, second)
    assert low <= high
    assert share_higher == pytest.approx(3 / 4)   # the NaN resample is dropped
