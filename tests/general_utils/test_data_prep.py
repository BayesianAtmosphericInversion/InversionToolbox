"""
Data preparation (general_utils/data_prep.py): scaling, zero-column handling,
whitening and the PAMILT GCV wrapper.
"""

import numpy as np
import pytest

from conftest import noisy_problem

from inversion_toolbox.general_utils import data_prep
from inversion_toolbox.models import model_utils


def least_squares(M, y):
    """Least-squares solution x of M x = y."""
    return np.linalg.lstsq(M, y, rcond=None)[0]


# --- scaleDataVB --------------------------------------------------------------------

def test_scaleDataVB(dense_data):
    """scaleDataVB scales y to max 1 and M (plus extras) by the same factor."""
    y, M, _ = dense_data
    extra = 2.0 * M

    y_s, M_s, extra_s = data_prep.scaleDataVB(y, M, extra)
    factor = data_prep.getScalingFactorVB(y)

    assert np.max(y_s) == pytest.approx(1.0)
    np.testing.assert_allclose(M_s, M / factor)
    np.testing.assert_allclose(extra_s, extra / factor)
    # y and M share the factor, so the source x is unchanged
    np.testing.assert_allclose(least_squares(M_s, y_s), least_squares(M, y))


def test_scaleDataVB_rejects_all_zero_y(dense_data):
    """An all-zero y cannot be scaled."""
    _, M, _ = dense_data
    with pytest.raises(ValueError):
        data_prep.scaleDataVB(np.zeros(M.shape[0]), M)
    with pytest.raises(ValueError):
        data_prep.getScalingFactorVB(np.zeros(M.shape[0]))


# --- scaleDataGibbs -----------------------------------------------------------------

def test_scaleDataGibbs(dense_data):
    """scaleDataGibbs scales the largest column norm of M to 1 and y by the same factor."""
    y, M, _ = dense_data
    extra = 3.0 * M

    y_s, M_s, extra_s = data_prep.scaleDataGibbs(y, M, extra)
    factor = data_prep.getScalingFactorGibbs(y, M)

    assert np.max(np.linalg.norm(M_s, axis=0)) == pytest.approx(1.0)
    np.testing.assert_allclose(y_s, y / factor)
    np.testing.assert_allclose(extra_s, extra / factor)
    np.testing.assert_allclose(least_squares(M_s, y_s), least_squares(M, y))


def test_scaleDataGibbs_rejects_all_zero_M(dense_data):
    """An all-zero M cannot be scaled."""
    y, M, _ = dense_data
    with pytest.raises(ValueError):
        data_prep.scaleDataGibbs(y, np.zeros_like(M))
    with pytest.raises(ValueError):
        data_prep.getScalingFactorGibbs(y, np.zeros_like(M))


# --- scaleDataPAMILT ----------------------------------------------------------------

def test_scaleDataPAMILT(dense_data):
    """scaleDataPAMILT scales y and M to max 1 and returns the matching x scale factor."""
    y, M, _ = dense_data

    y_s, M_s, x_scale_factor = data_prep.scaleDataPAMILT(y, M)
    y_scale_factor, x_scale_factor_again = data_prep.getScalingFactorPAMILT(y, M)

    assert x_scale_factor == x_scale_factor_again
    assert np.max(np.abs(y_s)) == pytest.approx(1.0)
    assert np.max(np.abs(M_s)) == pytest.approx(1.0)
    np.testing.assert_allclose(y_s, y / y_scale_factor)
    # the source in scaled space is x_true multiplied by the returned factor
    np.testing.assert_allclose(least_squares(M_s, y_s), x_scale_factor * least_squares(M, y))


def test_scaleDataPAMILT_rejects_all_zero_y(dense_data):
    """An all-zero y cannot be scaled."""
    _, M, _ = dense_data
    with pytest.raises(ValueError):
        data_prep.scaleDataPAMILT(np.zeros(M.shape[0]), M)


def test_lambdaGCVPAMILT_matches_gcv(dense_data):
    """lambdaGCVPAMILT is a thin wrapper around model_utils.gcv."""
    y, M, _ = dense_data
    y_s, M_s, _ = data_prep.scaleDataPAMILT(y, M)

    assert data_prep.lambdaGCVPAMILT(y_s, M_s) == model_utils.gcv(*model_utils.csvd(M_s), y_s)


# --- dropZeroColumns / restoreZeroColumns -------------------------------------------

@pytest.fixture(name="matrix_with_zero_columns")
def fixture_matrix_with_zero_columns():
    """Random 8 x 6 matrix with columns 1 and 4 set to zero."""
    rng = np.random.default_rng(4)
    M = rng.random((8, 6))
    M[:, [1, 4]] = 0.0
    return M


def test_dropZeroColumns_drops_only_zero_columns(matrix_with_zero_columns):
    """Only the zero columns of M are dropped, from M and from the extra matrices."""
    M = matrix_with_zero_columns
    Mh = M + 1.0

    M_trim, cols_keep, Mh_trim = data_prep.dropZeroColumns(M, Mh)

    np.testing.assert_array_equal(cols_keep, [0, 2, 3, 5])
    np.testing.assert_array_equal(M_trim, M[:, cols_keep])
    # extra matrices lose the same columns, even though theirs are not zero
    np.testing.assert_array_equal(Mh_trim, Mh[:, cols_keep])


def test_restoreZeroColumns_round_trip(matrix_with_zero_columns):
    """restoreZeroColumns undoes dropZeroColumns for vectors and matrices."""
    M = matrix_with_zero_columns
    _, cols_keep = data_prep.dropZeroColumns(M)
    x_full = np.arange(1.0, 7.0)
    x_full[[1, 4]] = 0.0

    restored_vector = data_prep.restoreZeroColumns(x_full[cols_keep], cols_keep, M.shape[1])
    np.testing.assert_array_equal(restored_vector, x_full)

    sigma_trim = np.outer(x_full[cols_keep], x_full[cols_keep]) + np.eye(len(cols_keep))
    restored_matrix = data_prep.restoreZeroColumns(sigma_trim, cols_keep, M.shape[1])
    assert restored_matrix.shape == (6, 6)
    np.testing.assert_array_equal(restored_matrix[np.ix_(cols_keep, cols_keep)], sigma_trim)
    assert np.all(restored_matrix[[1, 4], :] == 0) and np.all(restored_matrix[:, [1, 4]] == 0)


def test_dropZeroColumns_rejects_all_zero_M():
    """An all-zero M raises ValueError."""
    with pytest.raises(ValueError):
        data_prep.dropZeroColumns(np.zeros((4, 3)))


def test_restoreZeroColumns_rejects_3d_input():
    """A 3-D input raises ValueError."""
    with pytest.raises(ValueError):
        data_prep.restoreZeroColumns(np.zeros((2, 2, 2)), np.array([0, 1]), 3)


# --- whitening ----------------------------------------------------------------------

def test_whitening_turns_observation_covariance_into_identity():
    """Whitening maps the observation covariance to the identity."""
    y, M, x_true = noisy_problem(np.array([3.0, 7.0, 5.0]), p=10)
    rng = np.random.default_rng(5)
    A = rng.normal(size=(10, 10))
    R_obs = A @ A.T + np.eye(10)

    y_w, M_w = data_prep.whiteningMeasurementsObservationErr(y, M, R_obs)
    # whitening the identity matrix exposes the whitening operator W itself
    _, W = data_prep.whiteningMeasurementsObservationErr(np.zeros(10), np.eye(10), R_obs)

    np.testing.assert_allclose(W @ R_obs @ W.T, np.eye(10), atol=1e-10)
    # whitening is linear: the whitened residual is the whitened original residual
    np.testing.assert_allclose(y_w - M_w @ x_true, W @ (y - M @ x_true))
