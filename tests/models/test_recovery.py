"""
Recovery: on a well-determined problem (p > n) with small measurement noise, every
Bayesian model must recover a source that matches its prior (model_factories.PRIOR_DATA).
A typo in any update equation shows up here.

PAMILTSource (and hence PAMILTCorrection) is deliberately excluded due two 2 facts:
- first is the number of required iterations for convergence,
- second is the variability based on lambda.
"""

import numpy as np
import pytest

from model_factories import VB_FACTORIES, GIBBS_FACTORIES, PRIOR_DATA


def relative_error(x_hat, x_true):
    """Relative L2 error of x_hat with respect to x_true."""
    return np.linalg.norm(x_hat - x_true) / np.linalg.norm(x_true)


@pytest.mark.parametrize("name", VB_FACTORIES)
def test_vb_recovers_prior_matched_source(name, request):
    """VB models recover a source that matches their prior."""
    y, M, x_true = request.getfixturevalue(PRIOR_DATA[name])
    x_hat, _, _ = VB_FACTORIES[name](flag_check_convergence=False).fit(y, M).getFittedValues()

    # 1% measurement noise; observed errors are 0.3-1.6%
    assert relative_error(x_hat, x_true) < 5e-2


@pytest.mark.parametrize("name", GIBBS_FACTORIES)
def test_gibbs_recovers_prior_matched_source(name, request):
    """Gibbs models recover a source that matches their prior."""
    y, M, x_true = request.getfixturevalue(PRIOR_DATA[name])
    x_hat, _, _ = GIBBS_FACTORIES[name](flag_check_convergence=False).fit(y, M).getFittedValues()

    # 1% measurement noise; observed errors are 0.3-2.3%
    assert relative_error(x_hat, x_true) < 5e-2


@pytest.mark.parametrize("name", GIBBS_FACTORIES)
def test_gibbs_is_reproducible_with_seed(name, request):
    """The same seed gives identical Gibbs results."""
    y, M, _ = request.getfixturevalue(PRIOR_DATA[name])
    factory = GIBBS_FACTORIES[name]
    first = factory(seed=7, flag_check_convergence=False).fit(y, M).getFittedValues()
    second = factory(seed=7, flag_check_convergence=False).fit(y, M).getFittedValues()

    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
