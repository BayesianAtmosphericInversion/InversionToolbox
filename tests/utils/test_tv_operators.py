"""
Total-variation finite-difference operators (models/model_utils.py).

gradAdj must be the exact adjoint of gradFwd: <D x, y> == <x, D^T y> for all x, y.
PAMILTSource's TV gradient step relies on this.
"""

import numpy as np
import pytest

from inversion_toolbox.models import model_utils


@pytest.mark.parametrize("n", [1, 2, 10])
def test_gradAdj_is_adjoint_of_gradFwd(n):
    """<D x, y> == <x, D^T y> for random x, y."""
    rng = np.random.default_rng(n)
    for _ in range(5):
        x, y = rng.normal(size=n), rng.normal(size=n)
        assert np.isclose(model_utils.gradFwd(x) @ y, x @ model_utils.gradAdj(y))


@pytest.mark.parametrize("n", [1, 2, 10])
def test_column_vectors_match_flat_vectors(n):
    """(n, 1) column inputs give the same result as flat (n,) inputs."""
    # the models pass x_hat as an (n,1) column; results must equal the flat (n,) case
    rng = np.random.default_rng(n)
    x = rng.normal(size=n)
    column = x.reshape(-1, 1)

    for operator in (model_utils.gradFwd, model_utils.gradAdj):
        result = operator(column)
        assert result.shape == (n, 1)
        np.testing.assert_array_equal(result.reshape(-1), operator(x))


@pytest.mark.parametrize("n", [1, 2, 10])
def test_gradFwd_of_constant_vector_is_zero(n):
    """The forward difference of a constant vector is zero."""
    np.testing.assert_array_equal(model_utils.gradFwd(np.full(n, 3.5)), np.zeros(n))


def test_gradFwd_matches_forward_difference():
    """gradFwd matches a hand-computed forward difference."""
    x = np.array([1.0, 4.0, 2.0, 2.0])
    np.testing.assert_array_equal(model_utils.gradFwd(x), [3.0, -2.0, 0.0, 0.0])
