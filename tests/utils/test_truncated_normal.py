"""
Moments of a truncated normal distribution (models/model_utils.py).

translateMomentsNormalToTruncatedNormalVector is used by every VB positivity
update and by ElasticBilinearModel's bias-correction update, so it is checked
against scipy.stats.truncnorm in all three of its code paths:
    - stable branch (bounds not far in the tails),
    - lower-tail branch (lower bound far above the mean),
    - upper-tail branch (upper bound far below the mean).
"""

import numpy as np
import pytest
from scipy.stats import truncnorm

from inversion_toolbox.models import model_utils


def scipy_moments(mu, var, a, b):
    """First and second moments of tN(mu, var, [a, b]) computed with scipy."""
    sd = np.sqrt(var)
    a_std, b_std = (a - mu) / sd, (b - mu) / sd
    mean = truncnorm.mean(a_std, b_std, loc=mu, scale=sd)
    second = truncnorm.var(a_std, b_std, loc=mu, scale=sd) + mean ** 2
    return mean, second


CASES = {
    # name: (mu, var, a, b)
    "stable_positive_halfline": (np.array([0.5, -0.3, 2.0, 0.0]), np.array([1.0, 0.5, 4.0, 2.0]), 0.0, np.inf),
    "stable_finite_interval": (np.array([0.0, 0.4, -0.8]), np.array([0.3, 1.0, 0.1]), -1.1, 1.1),
    "lower_tail_positive_halfline": (np.array([-8.0, -20.0, -5.0]), np.array([0.25, 1.0, 0.5]), 0.0, np.inf),
    "upper_tail_finite_interval": (np.array([5.0, 9.0]), np.array([0.1, 0.5]), -1.1, 1.1),
}


@pytest.mark.parametrize("mu, var, a, b", CASES.values(), ids=CASES.keys())
def test_moments_match_scipy(mu, var, a, b):
    """Truncated-normal moments match scipy.stats.truncnorm."""
    first, second = model_utils.translateMomentsNormalToTruncatedNormalVector(mu, var, a, b)
    ref_first, ref_second = scipy_moments(mu, var, a, b)

    np.testing.assert_allclose(first, ref_first, rtol=1e-6)
    np.testing.assert_allclose(second, ref_second, rtol=1e-6)


def test_mixed_vector_hits_all_branches_at_once():
    """A vector touching all three branches still matches scipy."""
    # one element per branch: stable, far below a (lower tail), far above b (upper tail)
    mu = np.array([0.2, -6.0, 6.0])
    var = np.array([0.5, 0.3, 0.3])
    a, b = -1.1, 1.1

    first, second = model_utils.translateMomentsNormalToTruncatedNormalVector(mu, var, a, b)
    ref_first, ref_second = scipy_moments(mu, var, a, b)

    np.testing.assert_allclose(first, ref_first, rtol=1e-6)
    np.testing.assert_allclose(second, ref_second, rtol=1e-6)


@pytest.mark.parametrize("mu, var, a, b", CASES.values(), ids=CASES.keys())
def test_moments_are_valid_for_the_interval(mu, var, a, b):
    """The mean lies in [a, b] and the variance is non-negative."""
    first, second = model_utils.translateMomentsNormalToTruncatedNormalVector(mu, var, a, b)

    assert np.all(first >= a) and np.all(first <= b)
    # second moment >= first moment squared (non-negative variance)
    assert np.all(second - first ** 2 >= -1e-12)


def test_normalToPositive_is_the_positive_halfline_case():
    """normalToPositive equals truncation to [0, inf)."""
    mu, var = np.array([0.5, -2.0, 3.0]), np.array([1.0, 0.5, 2.0])

    np.testing.assert_allclose(
        model_utils.normalToPositive(mu, var),
        model_utils.translateMomentsNormalToTruncatedNormalVector(mu, var, 0, np.inf),
    )
