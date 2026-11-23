"""
Prior guess x_0.

With x_0 = 0 the x_0-aware updates (_update_x_x0, _update_V_x0, _update_L_psi_x0)
reduce algebraically to the plain updates, so the fit must be identical to x_0=None.
This checks the duplicated x_0 code paths of every Bayesian model. For Gibbs, the
same seed gives the same random draws in the same order, so results match too.
"""

import numpy as np
import pytest

from conftest import noisy_problem
from model_factories import VB_FACTORIES, GIBBS_FACTORIES, PRIOR_DATA


def assert_same_fit(model_a, model_b):
    for a, b in zip(model_a.getFittedValues(), model_b.getFittedValues()):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", VB_FACTORIES)
def test_vb_zero_prior_guess_matches_plain_fit(name, request):
    y, M, _ = request.getfixturevalue(PRIOR_DATA[name])
    factory = VB_FACTORIES[name]
    plain = factory(flag_check_convergence=False).fit(y, M)
    with_x0 = factory(flag_check_convergence=False, x_0=np.zeros(M.shape[1])).fit(y, M)

    assert_same_fit(plain, with_x0)


@pytest.mark.parametrize("name", GIBBS_FACTORIES)
def test_gibbs_zero_prior_guess_matches_plain_fit(name, request):
    y, M, _ = request.getfixturevalue(PRIOR_DATA[name])
    factory = GIBBS_FACTORIES[name]
    plain = factory(flag_check_convergence=False, seed=3).fit(y, M)
    with_x0 = factory(flag_check_convergence=False, seed=3, x_0=np.zeros(M.shape[1])).fit(y, M)

    assert_same_fit(plain, with_x0)


@pytest.mark.parametrize("name", VB_FACTORIES)
def test_vb_prior_guess_pulls_estimate_towards_x0(name, request):
    # Underdetermined problem (p = n/2): the data alone cannot pin x down, so the prior guess matters.
    _, _, x_true = request.getfixturevalue(PRIOR_DATA[name])
    y, M, _ = noisy_problem(x_true, p=x_true.shape[0] // 2)
    factory = VB_FACTORIES[name]

    without = factory(flag_check_convergence=False).fit(y, M).getFittedValues()[0]
    with_x0 = factory(flag_check_convergence=False, x_0=x_true).fit(y, M).getFittedValues()[0]

    assert np.linalg.norm(with_x0 - x_true) < np.linalg.norm(without - x_true)
