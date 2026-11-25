"""
Robust univariate location estimate used by PAMILT's kernel normalization
(PAMILTCorrection._unimcd_location, reweighted minimum covariance determinant).

Checked through properties a robust location estimate must have.
"""

import numpy as np
import pytest

from inversion_toolbox.models.bias_corr import PAMILTCorrection

location = PAMILTCorrection._unimcd_location


def h_for(y):
    """Default subset size h (75% of the sample)."""
    return int(np.floor(0.75 * len(y) + 0.5))


def test_constant_sample_returns_the_constant():
    """A constant sample has that constant as its location."""
    y = np.full(10, 3.2)
    assert location(y, h_for(y)) == pytest.approx(3.2)


@pytest.mark.parametrize("scale, shift", [(2.5, 7.0), (0.01, -3.0), (1e4, 0.0)])
def test_shift_and_scale_equivariance(scale, shift):
    """Location moves with an affine transform of the sample."""
    y = np.random.default_rng(1).normal(size=50)

    assert location(scale * y + shift, h_for(y)) == pytest.approx(scale * location(y, h_for(y)) + shift, rel=1e-10)


def test_far_outliers_are_ignored():
    """Far outliers do not move the robust location."""
    rng = np.random.default_rng(2)
    clean = rng.normal(loc=5.0, scale=1.0, size=60)
    contaminated = np.concatenate([clean, [100.0, 120.0, 95.0, -80.0, 150.0, 110.0, -60.0, 90.0]])

    robust = location(contaminated, h_for(contaminated))

    # the plain mean is dragged far away, the robust location is not
    assert abs(contaminated.mean() - clean.mean()) > 3
    assert abs(robust - clean.mean()) < 0.5


def test_order_of_the_sample_does_not_matter():
    """Permuting the sample does not change the location."""
    rng = np.random.default_rng(3)
    y = rng.normal(size=40)

    assert location(rng.permutation(y), h_for(y)) == pytest.approx(location(y, h_for(y)), rel=1e-12)


def test_full_subset_without_outliers_returns_the_mean():
    """With h = n and no outliers the location is the plain mean."""
    # evenly spread sample: no point is flagged by the reweighting step
    y = np.linspace(0.0, 10.0, 21)

    assert location(y, len(y)) == pytest.approx(y.mean())


@pytest.mark.parametrize("y, h", [
    (np.array([]), 1),
    (np.array([1.0, np.nan, 2.0]), 2),
    (np.array([1.0, np.inf, 2.0]), 2),
    (np.array([1.0, 2.0, 3.0]), 0),
    (np.array([1.0, 2.0, 3.0]), 4),
], ids=["empty", "nan", "inf", "h_zero", "h_above_n"])
def test_invalid_input_raises(y, h):
    """Empty/non-finite samples and out-of-range h raise ValueError."""
    with pytest.raises(ValueError):
        location(y, h)
