"""
Shape consistency of everything a user reads after fit(), across all models.

Convention (shared by every model family):
    getFittedValues() x_hat      (n,)       -- never (n, 1)
    getFittedValues() sigma_x    (n, n)
    getFittedValues() omega_hat  scalar     (PAMILTSource: value of the regularization term)
    bias corrections             (p,) each  (Elastic/ElasticGP: tuple of 3; PAMILT: h_hat)
    predict()                    (p,)
    getHistory() entries         same shape as the matching fitted value
    getFittedSamples() (Gibbs)   (n,) per x sample, scalar per omega sample

The stored attributes are column vectors in every model and wrapper (the accessors above
flatten them): model.x_hat is (n, 1); the bias corrections hh_hat/hv_hat/ht_hat
(Elastic, ElasticGP) and h_hat (PAMILT) are (p, 1).

Checked for every code path that reshapes x_hat: default fit, positivity, prior guess x_0
and warm start (skip_standard_init=True), and for all bias-correction wrappers.
"""

import numpy as np
import pytest

from model_factories import ALL_FACTORIES, GIBBS_FACTORIES, PRIOR_DATA, make_ridge, make_pamilt_source

from inversion_toolbox.general_utils import data_prep
from inversion_toolbox.models.bias_corr import ElasticBilinearModel, ElasticGPBilinearModel, PAMILTCorrection
from inversion_toolbox.models.true_release_model import TrueReleaseModel


# --- assertion helpers -----------------------------------------------------------------

def assert_vector(value, length):
    """Assert value is a 1-D array of the given length."""
    assert isinstance(value, np.ndarray), f"expected np.ndarray, got {type(value).__name__}"
    assert value.shape == (length,), f"expected shape ({length},), got {value.shape}"


def assert_matrix(value, rows, cols):
    """Assert value is a 2-D array of shape (rows, cols)."""
    assert isinstance(value, np.ndarray), f"expected np.ndarray, got {type(value).__name__}"
    assert value.shape == (rows, cols), f"expected shape ({rows}, {cols}), got {value.shape}"


def assert_scalar(value):
    """Assert value is a finite scalar."""
    assert np.ndim(value) == 0, f"expected a scalar, got shape {np.shape(value)}"
    assert np.isfinite(value)


# --- linear models: every variant that reshapes x_hat -----------------------------------

def fit_variant(name, variant, y, M, x_true):
    """Fit model `name` the way `variant` describes and return it."""
    if name == "TrueReleaseModel":
        model = TrueReleaseModel(x_true)
    else:
        kw = {"flag_check_convergence": False}
        if variant == "positivity":
            kw["positivity"] = True
        if variant == "prior_guess":
            kw["x_0"] = np.zeros(M.shape[1])
        model = ALL_FACTORIES[name](**kw)

    model.fit(y, M)

    if variant == "warm_start":
        # what a bias-correction wrapper does on every outer iteration after the first
        if name in GIBBS_FACTORIES:
            model._iter_count = model.warmup + 20
        else:
            model._iter_count = 5
        omega_hat = getattr(model, "omega_hat", None)
        model.fit(y, M, omega_hat=omega_hat, skip_standard_init=True)

    return model


def linear_cases():
    """Yield a pytest.param for every (model, fit variant) combination."""
    variants_for = {name: ["default", "positivity", "prior_guess", "warm_start"] for name in ALL_FACTORIES}
    variants_for["PAMILTSource"] = ["default", "positivity", "warm_start"]   # no prior guess x_0
    variants_for["TrueReleaseModel"] = ["default", "warm_start"]             # x is fixed

    for name, variants in variants_for.items():
        for variant in variants:
            yield pytest.param(name, variant, id=f"{name}-{variant}")


@pytest.mark.parametrize("name, variant", list(linear_cases()))
def test_linear_model_shapes(name, variant, request):
    """Linear models expose fitted values, predictions and history in the documented shapes."""
    y, M, x_true = request.getfixturevalue(PRIOR_DATA.get(name, "dense_data"))
    p, n = M.shape
    model = fit_variant(name, variant, y, M, x_true)

    assert_matrix(model.x_hat, n, 1)

    x_hat, sigma_x_hat, third = model.getFittedValues()
    assert_vector(x_hat, n)
    assert_matrix(sigma_x_hat, n, n)
    assert_scalar(third)

    assert_vector(model.predict(M), p)

    if name != "TrueReleaseModel":            # TrueReleaseModel keeps no history
        history = model.getHistory()
        assert len(history["x_hat"]) == model._iter_count
        for entry in history["x_hat"]:
            assert_vector(entry, n)
        for entry in history.get("omega_hat", []):
            assert_scalar(entry)

    if name in GIBBS_FACTORIES:
        x_samples, omega_samples = model.getFittedSamples()
        assert len(x_samples) == len(omega_samples) == model._iter_count - model.warmup
        for x_sample in x_samples:
            assert_vector(x_sample, n)
        for omega_sample in omega_samples:
            assert_scalar(omega_sample)


# --- bias-correction wrappers --------------------------------------------------------------

def measurement_coordinates(p):
    """Longitude, latitude, start and end (3 h windows) of p synthetic measurements."""
    rng = np.random.default_rng(3)
    start = rng.uniform(0, 48, p)
    return np.column_stack([rng.uniform(10, 20, p), rng.uniform(45, 55, p), start, start + 3.0])


def fit_elastic(y, M, Mh, Mv, Mt):
    """Fit a short ElasticBilinearModel(Ridge) run."""
    model = ElasticBilinearModel(make_ridge(flag_check_convergence=False), iter_count=3,
                                 index_L=np.eye(M.shape[0], k=-1), flag_check_convergence=False,
                                 show_progress=False)
    return model.fit(y, M, Mh, Mv, Mt)


def fit_elastic_gp(y, M, Mh, Mv, Mt):
    """Fit a short ElasticGPBilinearModel(Ridge) run."""
    model = ElasticGPBilinearModel(make_ridge(flag_check_convergence=False),
                                   l_h=2.0, l_v=2.0, l_t=6.0, sig_h=1e-2, sig_v=1e-2, sig_t=1e-2,
                                   iter_count=3, reduced_warmup_IM=None, flag_check_convergence=False,
                                   show_progress=False)
    return model.fit(y, M, Mh, Mv, Mt, train_coordinates=measurement_coordinates(M.shape[0]),
                     shvt=np.array([0.5, 0.25, 2.0]))


@pytest.mark.parametrize("fit_wrapper", [fit_elastic, fit_elastic_gp], ids=["Elastic", "ElasticGP"])
def test_bayesian_bilinear_shapes(fit_wrapper, biased_data):
    """Bayesian bias-correction wrappers expose results in the documented shapes."""
    y, M, Mh, Mv, Mt, _ = biased_data
    p, n = M.shape
    model = fit_wrapper(y, M, Mh, Mv, Mt)

    assert_matrix(model.x_hat, n, 1)
    for h in (model.hh_hat, model.hv_hat, model.ht_hat):
        assert_matrix(h, p, 1)

    x_hat, sigma_x_hat, omega_hat, bias_corr = model.getFittedValues()
    assert_vector(x_hat, n)
    assert_matrix(sigma_x_hat, n, n)
    assert_scalar(omega_hat)
    assert isinstance(bias_corr, tuple) and len(bias_corr) == 3
    for h in bias_corr:
        assert_vector(h, p)

    assert_vector(model.predict(M, Mh, Mv, Mt), p)

    history = model.getHistory()
    for entry in history["x_hat"]:
        assert_vector(entry, n)
    for key in history.keys() - {"x_hat"}:    # omega_hat, and for ElasticGP max_normalized_h, MSE
        for entry in history[key]:
            assert_scalar(entry)

    if isinstance(model, ElasticGPBilinearModel):
        for h in model.getRealFittedBiasCorrections():
            assert_vector(h, p)


def test_pamilt_correction_shapes(smooth_sparse_data):
    """PAMILTCorrection exposes results in the documented shapes."""
    y, M, _ = smooth_sparse_data
    p, n = M.shape
    y_scaled, M_scaled, scale_factor = data_prep.scaleDataPAMILT(y, M)
    model = PAMILTCorrection(make_pamilt_source(iter_count=1), scale_factor=scale_factor, iter_count=5,
                             early_stop_flag=False, flag_check_convergence=False, show_progress=False)
    model.fit(y_scaled, M_scaled)

    assert_matrix(model.x_hat, n, 1)
    assert_matrix(model.model_inner.x_hat, n, 1)
    assert_matrix(model.h_hat, p, 1)

    x_hat, h_hat = model.getFittedValues()
    assert_vector(x_hat, n)
    assert_vector(h_hat, p)

    assert_vector(model.predict(M), p)

    history = model.getHistory()
    for entry in history["x_hat"]:
        assert_vector(entry, n)
    for entry in history["h_hat"]:
        assert_vector(entry, p)
