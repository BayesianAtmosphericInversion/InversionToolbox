"""
ElasticGPBilinearModel driven by TrueReleaseModel (x fixed to the ground truth).

One short end-to-end run of the GP bias correction: with x known, only the three
Gaussian-process corrections are estimated. The run also exercises the GP-specific
convergence check (flag_check_convergence=True).
"""

import warnings

import numpy as np
import pytest

from inversion_toolbox.models.bias_corr import ElasticGPBilinearModel
from inversion_toolbox.models.true_release_model import TrueReleaseModel


ITER_COUNT = 10
SHVT = np.array([0.5, 0.25, 2.0])   # grid spacing (h, v, t) used to map corrections to real scale


def measurement_coordinates(p):
    """Longitude, latitude, start and end (3 h windows) of p synthetic measurements."""
    rng = np.random.default_rng(3)
    start = rng.uniform(0, 48, p)
    return np.column_stack([rng.uniform(10, 20, p), rng.uniform(45, 55, p), start, start + 3.0])


@pytest.fixture(name="fitted")
def fixture_fitted(biased_data):
    """Fit ElasticGPBilinearModel(TrueReleaseModel) once, recording its warnings."""
    y, M, Mh, Mv, Mt, x_true = biased_data
    model = ElasticGPBilinearModel(TrueReleaseModel(x_true),
                                   l_h=2.0, l_v=2.0, l_t=6.0,           # degrees, degrees, hours
                                   sig_h=1e-2, sig_v=1e-2, sig_t=1e-2,
                                   iter_count=ITER_COUNT, convergence_limit_iter=5,
                                   reduced_warmup_IM=None,               # inner model is not Gibbs
                                   show_progress=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        returned = model.fit(y, M, Mh, Mv, Mt, train_coordinates=measurement_coordinates(M.shape[0]), shvt=SHVT)

    return model, returned, caught, biased_data


def test_fit_returns_self_and_converges(fitted):
    """fit() returns self and emits no warnings."""
    model, returned, caught, _ = fitted

    assert returned is model
    assert [str(w.message) for w in caught] == []


def test_fitted_values_shapes(fitted):
    """Fitted values have the expected shapes and x_hat stays the ground truth."""
    model, _, _, (_, M, _, _, _, x_true) = fitted
    p, n = M.shape

    x_hat, sigma_x_hat, omega_hat, bias_corr = model.getFittedValues()

    np.testing.assert_allclose(x_hat, x_true)
    assert sigma_x_hat.shape == (n, n)
    assert np.isfinite(omega_hat) and omega_hat > 0
    assert len(bias_corr) == 3
    assert all(h.shape == (p,) and np.all(np.isfinite(h)) for h in bias_corr)


def test_predict_uses_the_fitted_corrected_matrix(fitted):
    """predict() applies the fitted corrected SRS matrix M_tilde."""
    model, _, _, (_, M, Mh, Mv, Mt, x_true) = fitted

    np.testing.assert_allclose(model.predict(M, Mh, Mv, Mt), model.M_tilde @ x_true)


def test_bias_correction_reduces_misfit(fitted):
    """The bias correction lowers the RMSE compared to the uncorrected model."""
    model, _, _, (y, M, Mh, Mv, Mt, x_true) = fitted

    uncorrected_rmse = np.sqrt(np.mean((y - M @ x_true) ** 2))

    # observed ratio is about 0.38
    assert model.rmse(y, M, Mh, Mv, Mt) < 0.6 * uncorrected_rmse


def test_history_tracks_gp_quantities(fitted):
    """History holds the GP-specific keys, one entry per iteration."""
    model, _, _, _ = fitted

    history = model.getHistory()

    assert set(history) == {"x_hat", "omega_hat", "max_normalized_h", "MSE"}
    assert all(len(values) == ITER_COUNT for values in history.values())


def test_real_scale_corrections_use_grid_spacing(fitted):
    """Real-scale corrections are the normalized ones times the grid spacing."""
    model, _, _, _ = fitted

    real_scale = model.getRealFittedBiasCorrections()

    for h_normalized, h_real, spacing in zip(model.getFittedValues()[3], real_scale, SHVT):
        np.testing.assert_allclose(h_real, h_normalized * spacing)
