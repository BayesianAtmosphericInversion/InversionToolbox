"""
The skip_standard_init contract.

Bias-correction wrappers call model_inner.fit() once normally and then, every outer
iteration, with skip_standard_init=True: the model must warm-start from its current
fitted state instead of resetting it. History (and Gibbs samples) are reset per call.
"""

import numpy as np
import pytest

from model_factories import make_ridge, make_gibbs_sparse, make_pamilt_source, ALL_FACTORIES, PRIOR_DATA


def test_vb_warm_start_continues_from_fitted_state(low_norm_data):
    """A VB warm start continues from the fitted state and resets history."""
    y, M, _ = low_norm_data
    model = make_ridge(flag_check_convergence=False).fit(y, M)
    x_converged = model.getFittedValues()[0]

    # what a wrapper does: shorten the inner loop, pass back the current omega_hat
    model._iter_count = 1
    model.fit(y, M, omega_hat=model.omega_hat, skip_standard_init=True)
    x_warm = model.getFittedValues()[0]

    x_cold = make_ridge(iter_count=1, convergence_limit_iter=1,
                        flag_check_convergence=False).fit(y, M).getFittedValues()[0]

    np.testing.assert_allclose(x_warm, x_converged, rtol=1e-3)
    # a single iteration from scratch is nowhere near the converged solution
    assert np.linalg.norm(x_cold - x_converged) > 0.1 * np.linalg.norm(x_converged)
    # history is reset for the new call
    assert len(model.getHistory()["x_hat"]) == 1


def test_gibbs_warm_start_starts_from_posterior_mean_and_resets_samples(sparse_data):
    """A Gibbs warm start begins at the posterior mean and resets samples and history."""
    y, M, _ = sparse_data
    model = make_gibbs_sparse(flag_check_convergence=False).fit(y, M)
    x_mean = model.getFittedValues()[0]

    # record the state the first sweep of the warm-started fit starts from
    start_points = []
    original_update_omega = model._update_omega

    def recording_update_omega():
        start_points.append(model.x_hat.copy())
        original_update_omega()

    model._update_omega = recording_update_omega

    model._iter_count = 150
    model.fit(y, M, omega_hat=model.omega_hat, skip_standard_init=True)

    np.testing.assert_allclose(start_points[0].reshape(-1), x_mean)
    assert len(model.getFittedSamples()[0]) == 150 - model.warmup
    assert len(model.getHistory()["x_hat"]) == 150


def test_optimisation_warm_start_keeps_x_and_lambda(smooth_sparse_data):
    """A PAMILTSource warm start keeps x_hat and lambda_reg."""
    y, M, _ = smooth_sparse_data
    model = make_pamilt_source(lambda_reg=None).fit(y, M)   # lambda_reg chosen by GCV
    x_before = model.x_hat.copy()
    lambda_before = model.lambda_reg

    model._iter_count = 1
    model.fit(2 * y, M, skip_standard_init=True)

    # lambda_reg is not re-selected (GCV on 2*y would differ) ...
    assert model.lambda_reg == lambda_before
    # ... and x_hat takes one step from where it was instead of restarting from zero:
    # the adaptive step moves the largest-gradient entry by exactly step_scale_x.
    assert np.max(np.abs(model.x_hat - x_before)) <= model._step_scale_x * (1 + 1e-12)
    assert np.linalg.norm(model.x_hat) > 0.5 * np.linalg.norm(x_before)


@pytest.mark.parametrize("name", ["Ridge", "GibbsSparse", "PAMILTSource"])
def test_warm_start_on_never_fitted_model_raises_clear_error(name, request):
    """A warm start before any fit raises a ValueError naming skip_standard_init."""
    y, M, _ = request.getfixturevalue(PRIOR_DATA[name])
    factory = ALL_FACTORIES[name]

    # the message must point the user at the cause (not e.g. numpy's own matmul ValueError)
    with pytest.raises(ValueError, match="skip_standard_init"):
        factory().fit(y, M, skip_standard_init=True)
