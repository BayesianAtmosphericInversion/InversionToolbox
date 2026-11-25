"""
Prior guess x_0.

With x_0 = 0 the x_0-aware updates (_update_x_x0, _update_V_x0, _update_L_psi_x0)
reduce algebraically to the plain updates, so the fit must be identical to x_0=None.
This checks the duplicated x_0 code paths of every Bayesian model. For Gibbs, the
same seed gives the same random draws in the same order, so results match too.
The same must hold with positivity=True, where the x_0-aware V/L updates have to use
the moments of x after the positivity truncation, exactly as the plain updates do.
"""

import numpy as np
import pytest

from conftest import noisy_problem
from model_factories import VB_FACTORIES, GIBBS_FACTORIES, BAYESIAN_FACTORIES, PRIOR_DATA


def assert_same_fit(model_a, model_b):
    """Assert both models have exactly the same fitted values."""
    # exact equality: with x_0 = 0 every extra term of the x_0 updates is an exact +0.0 and the
    # plain updates evaluate in the same order, so both fits must agree bit for bit
    # (any tolerance would hide rounding differences that Gibbs sweeps can amplify)
    for a, b in zip(model_a.getFittedValues(), model_b.getFittedValues()):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", VB_FACTORIES)
def test_vb_zero_prior_guess_matches_plain_fit(name, request):
    """VB with x_0 = 0 matches the plain fit."""
    y, M, _ = request.getfixturevalue(PRIOR_DATA[name])
    factory = VB_FACTORIES[name]
    plain = factory(flag_check_convergence=False).fit(y, M)
    with_x0 = factory(flag_check_convergence=False, x_0=np.zeros(M.shape[1])).fit(y, M)

    assert_same_fit(plain, with_x0)


@pytest.mark.parametrize("name", GIBBS_FACTORIES)
def test_gibbs_zero_prior_guess_matches_plain_fit(name, request):
    """Gibbs with x_0 = 0 and the same seed matches the plain fit."""
    y, M, _ = request.getfixturevalue(PRIOR_DATA[name])
    factory = GIBBS_FACTORIES[name]
    plain = factory(flag_check_convergence=False, seed=3).fit(y, M)
    with_x0 = factory(flag_check_convergence=False, seed=3, x_0=np.zeros(M.shape[1])).fit(y, M)

    assert_same_fit(plain, with_x0)


@pytest.mark.parametrize("name", BAYESIAN_FACTORIES)
def test_zero_prior_guess_with_positivity_matches_plain_fit(name):
    """With positivity, x_0 = 0 still matches the plain fit."""
    # source with negative entries, so the positivity truncation actually changes the moments
    y, M, _ = noisy_problem(np.array([5.0, -3.0, 8.0, -1.0, 4.0, 2.0]), p=60)
    factory = BAYESIAN_FACTORIES[name]
    kw = {"positivity": True, "flag_check_convergence": False}
    plain = factory(**kw).fit(y, M)
    with_x0 = factory(**kw, x_0=np.zeros(M.shape[1])).fit(y, M)

    assert_same_fit(plain, with_x0)


@pytest.mark.parametrize("name", VB_FACTORIES)
def test_vb_prior_guess_pulls_estimate_towards_x0(name, request):
    """On an underdetermined problem, x_0 pulls the VB estimate towards it."""
    # Underdetermined problem (p = n/2): the data alone cannot pin x down, so the prior guess matters.
    _, _, x_true = request.getfixturevalue(PRIOR_DATA[name])
    y, M, _ = noisy_problem(x_true, p=x_true.shape[0] // 2)
    factory = VB_FACTORIES[name]

    without = factory(flag_check_convergence=False).fit(y, M).getFittedValues()[0]
    with_x0 = factory(flag_check_convergence=False, x_0=x_true).fit(y, M).getFittedValues()[0]

    assert np.linalg.norm(with_x0 - x_true) < np.linalg.norm(without - x_true)
