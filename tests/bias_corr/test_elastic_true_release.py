"""
ElasticBilinearModel driven by TrueReleaseModel (x fixed to the ground truth).

With x known, only the bias correction is estimated, which makes this a cheap
end-to-end check of the outer loop, predict() and the fitted bias corrections.
"""

import numpy as np
import pytest

from inversion_toolbox.models.bias_corr import ElasticBilinearModel
from inversion_toolbox.models.true_release_model import TrueReleaseModel


@pytest.fixture(name="fitted")
def fixture_fitted(biased_data):
    """Fit ElasticBilinearModel(TrueReleaseModel) once."""
    y, M, Mh, Mv, Mt, x_true = biased_data
    p = M.shape[0]
    model = ElasticBilinearModel(TrueReleaseModel(x_true), iter_count=20, index_L=np.zeros((p, p)),
                                 flag_check_convergence=False, show_progress=False)
    model.fit(y, M, Mh, Mv, Mt)
    return model, biased_data


def test_fit_returns_self(biased_data):
    """fit() returns self."""
    y, M, Mh, Mv, Mt, x_true = biased_data
    p = M.shape[0]
    model = ElasticBilinearModel(TrueReleaseModel(x_true), iter_count=2, index_L=np.zeros((p, p)),
                                 flag_check_convergence=False, show_progress=False)

    assert model.fit(y, M, Mh, Mv, Mt) is model


def test_fitted_values_shapes(fitted):
    """Fitted values have the expected shapes and x_hat stays the ground truth."""
    model, (_, M, _, _, _, x_true) = fitted
    p, n = M.shape

    x_hat, sigma_x_hat, omega_hat, bias_corr = model.getFittedValues()

    np.testing.assert_allclose(x_hat, x_true)
    assert sigma_x_hat.shape == (n, n)
    assert np.isfinite(omega_hat) and omega_hat > 0
    assert len(bias_corr) == 3
    assert all(h.shape == (p,) for h in bias_corr)


def test_predict_uses_the_fitted_corrected_matrix(fitted):
    """predict() applies the fitted corrected SRS matrix M_tilde."""
    model, (_, M, Mh, Mv, Mt, x_true) = fitted

    np.testing.assert_allclose(model.predict(M, Mh, Mv, Mt), model.M_tilde @ x_true)


def test_bias_correction_reduces_misfit(fitted):
    """The bias correction lowers the RMSE compared to the uncorrected model."""
    model, (y, M, Mh, Mv, Mt, x_true) = fitted

    uncorrected_rmse = np.sqrt(np.mean((y - M @ x_true) ** 2))

    # the three correction axes are only partially identifiable from one dataset,
    # so the misfit is reduced substantially, not removed
    assert model.rmse(y, M, Mh, Mv, Mt) < 0.75 * uncorrected_rmse
