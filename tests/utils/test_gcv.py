"""
Generalized Cross-Validation for Tikhonov regularization (models/model_utils.py).

The SVD-based implementation is checked against the textbook definition,
computed directly with matrices:

    x_lam = (A^T A + lam^2 I)^-1 A^T b
    G(lam) = ||b - A x_lam||^2 / trace(I - A (A^T A + lam^2 I)^-1 A^T)^2
"""

import numpy as np
import pytest

from inversion_toolbox.models import model_utils


def direct_gcv(A, b, lam):
    """Textbook GCV function value, computed without any SVD."""
    n = A.shape[1]
    regularized_inverse = np.linalg.inv(A.T @ A + lam ** 2 * np.eye(n))
    x_lam = regularized_inverse @ A.T @ b
    influence = A @ regularized_inverse @ A.T
    return np.linalg.norm(b - A @ x_lam) ** 2 / np.trace(np.eye(A.shape[0]) - influence) ** 2


@pytest.fixture(name="problem")
def fixture_problem():
    """Overdetermined, mildly ill-conditioned problem with noisy right-hand side."""
    rng = np.random.default_rng(0)
    p, n = 40, 8
    A = rng.normal(size=(p, n)) @ np.diag(np.logspace(0, -3, n))
    b = A @ rng.normal(size=n) + 0.01 * rng.normal(size=p)
    return A, b


def svd_inputs(A, b):
    """Arguments of gcvfun as gcv() prepares them from csvd(A)."""
    U, s = model_utils.csvd(A)
    beta = U.T @ b
    delta0 = np.linalg.norm(b) ** 2 - np.linalg.norm(beta) ** 2
    return s ** 2, beta, delta0, A.shape[0] - A.shape[1]


@pytest.mark.parametrize("lam", [1e-4, 1e-2, 0.3, 2.0])
def test_gcvfun_matches_textbook_definition(problem, lam):
    """gcvfun equals the textbook GCV function."""
    A, b = problem
    s2, beta, delta0, mn = svd_inputs(A, b)

    assert np.isclose(model_utils.gcvfun(lam, s2, beta, delta0, mn), direct_gcv(A, b, lam), rtol=1e-8)


def test_gcv_and_recoverGCVLambdas_agree(problem):
    """gcv and recoverGCVLambdas select the same lambda."""
    A, b = problem
    _, _, reg_min = model_utils.recoverGCVLambdas(A, b)

    assert model_utils.gcv(*model_utils.csvd(A), b) == reg_min


def test_recoverGCVLambdas_curve_matches_gcvfun(problem):
    """The returned GCV curve matches the textbook definition."""
    A, b = problem
    reg_param, G, _ = model_utils.recoverGCVLambdas(A, b)

    assert reg_param.shape == G.shape
    for lam, g in zip(reg_param[::40], G[::40]):
        assert np.isclose(g, direct_gcv(A, b, lam), rtol=1e-8)


def test_gcv_returns_minimizer_of_gcv_function(problem):
    """gcv returns the minimizer of the GCV function on a dense grid."""
    A, b = problem
    lam_hat = model_utils.gcv(*model_utils.csvd(A), b)
    _, s = model_utils.csvd(A)

    G_hat = direct_gcv(A, b, lam_hat)
    dense_grid = np.geomspace(s[-1], s[0], 2000)
    G_grid = np.array([direct_gcv(A, b, lam) for lam in dense_grid])

    assert G_hat <= G_grid.min() * (1 + 1e-6)


def test_csvd_returns_singular_values_and_orthonormal_U(problem):
    """csvd returns sorted singular values and an orthonormal U spanning A's columns."""
    A, _ = problem
    U, s = model_utils.csvd(A)

    np.testing.assert_allclose(s, np.linalg.svd(A, compute_uv=False))
    assert np.all(np.diff(s) <= 0)
    np.testing.assert_allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-12)
    # U spans the column space of A
    np.testing.assert_allclose(U @ (U.T @ A), A, atol=1e-12)
