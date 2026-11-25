"""
Edge cases of problem shape and data: a single source element, all-zero columns in M,
and underdetermined problems (p < n).
"""

import numpy as np
import pytest

from model_factories import (make_ridge, make_sparse, make_lsapc, make_gibbs_sparse,
                             make_gibbs_lsapc, make_pamilt_source, VB_FACTORIES, PRIOR_DATA)

from inversion_toolbox.general_utils import data_generation_test_only as data_gen


SINGLE_ELEMENT_FACTORIES = {
    "Ridge": make_ridge,
    "LSAPC": make_lsapc,
    "GibbsSparse": make_gibbs_sparse,
    "GibbsLSAPC": make_gibbs_lsapc,
}


@pytest.mark.parametrize("factory", SINGLE_ELEMENT_FACTORIES.values(), ids=SINGLE_ELEMENT_FACTORIES.keys())
def test_single_source_element(factory):
    """Models handle n = 1 and recover the single source value."""
    y, M, x_true = data_gen.generateData(shape_M=(20, 1), noise_var=0.1)
    model = factory(flag_check_convergence=False).fit(y, M)

    x_hat, sigma_x_hat, omega_hat = model.getFittedValues()

    assert x_hat.shape == (1,)
    assert sigma_x_hat.shape == (1, 1)
    assert np.all(np.isfinite(x_hat)) and np.all(np.isfinite(sigma_x_hat)) and np.isfinite(omega_hat)
    np.testing.assert_allclose(x_hat, x_true, rtol=0.05)


def test_pamilt_source_rejects_single_source_element():
    """PAMILTSource raises ValueError for n = 1."""
    y, M, _ = data_gen.generateData(shape_M=(20, 1), noise_var=0.1)

    with pytest.raises(ValueError):
        make_pamilt_source().fit(y, M)


# PAMILTSource is excluded (see the module docstring of test_recovery.py).
ZERO_COLUMN_CASES = [
    pytest.param("Ridge", make_ridge, id="Ridge"),
    pytest.param("Sparse", make_sparse, id="Sparse"),
    pytest.param("LSAPC", make_lsapc, id="LSAPC"),
    pytest.param("GibbsSparse", make_gibbs_sparse, id="GibbsSparse"),
    pytest.param("GibbsLSAPC", make_gibbs_lsapc, id="GibbsLSAPC"),
]


def with_zero_column(y_M_x, column):
    """
    Zero one column of M (a source cell no measurement is sensitive to) and recompute
    y with the same noise the fixture added.
    """
    y, M, x_true = y_M_x
    noise = y - M @ x_true
    M = M.copy()
    M[:, column] = 0.0
    return M @ x_true + noise, M, x_true


@pytest.mark.parametrize("name, factory", ZERO_COLUMN_CASES)
def test_all_zero_column_gives_finite_results(name, factory, request):
    """An all-zero column in M gives finite results and still recovers the identifiable part."""
    column = 2
    y, M, x_true = with_zero_column(request.getfixturevalue(PRIOR_DATA[name]), column)
    model = factory(flag_check_convergence=False).fit(y, M)

    x_hat, sigma_x_hat, omega_hat = model.getFittedValues()

    assert np.all(np.isfinite(x_hat)) and np.all(np.isfinite(sigma_x_hat)) and np.isfinite(omega_hat)
    # the identifiable part of the source is still recovered
    identifiable = np.arange(M.shape[1]) != column
    error = np.linalg.norm(x_hat[identifiable] - x_true[identifiable]) / np.linalg.norm(x_true[identifiable])
    assert error < 5e-2


@pytest.mark.parametrize("factory", VB_FACTORIES.values(), ids=VB_FACTORIES.keys())
def test_underdetermined_problem_gives_finite_results(factory):
    """VB models give finite results for p < n."""
    y, M, _ = data_gen.generateData(shape_M=(5, 10), noise_var=0.1)
    model = factory(flag_check_convergence=False).fit(y, M)

    x_hat, sigma_x_hat, omega_hat = model.getFittedValues()

    assert np.all(np.isfinite(x_hat)) and np.all(np.isfinite(sigma_x_hat)) and np.isfinite(omega_hat)
    assert model.predict(M).shape == (5,)
