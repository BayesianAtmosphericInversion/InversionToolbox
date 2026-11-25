"""
Early stopping (early_stop_flag) of the optimisation models.

Unlike the convergence check, early stopping actually breaks out of the fit loop.
Relative changes are only compared from the third iteration on (iter_i > 1).
"""

import warnings

import numpy as np
import pytest

from model_factories import make_pamilt_source

from inversion_toolbox.general_utils import data_prep
from inversion_toolbox.models.bias_corr import PAMILTCorrection
from inversion_toolbox.models.general_model import ConvergenceWarning


@pytest.fixture(name="pamilt_data")
def fixture_pamilt_data(smooth_sparse_data):
    """PAMILT-scaled smooth sparse data and its scale factor."""
    y, M, _ = smooth_sparse_data
    y_scaled, M_scaled, scale_factor = data_prep.scaleDataPAMILT(y, M)
    return y_scaled, M_scaled, scale_factor


def make_pamilt_correction(scale_factor, **kw):
    """PAMILTCorrection(PAMILTSource) with quiet test defaults."""
    inner = make_pamilt_source(iter_count=1)
    return PAMILTCorrection(inner, **{"scale_factor": scale_factor, "iter_count": 200,
                                      "show_progress": False, **kw})


# --- PAMILTSource (GeneralOptimisationX) -----------------------------------------

def test_source_stops_early_with_loose_tolerance(pamilt_data):
    """PAMILTSource stops at the first possible iteration with an infinite x_tol."""
    y, M, _ = pamilt_data
    model = make_pamilt_source(iter_count=300, early_stop_flag=True, x_tol=np.inf).fit(y, M)

    # first possible stop is after the third iteration
    assert len(model.getHistory()["x_hat"]) == 3


def test_source_runs_all_iterations_without_early_stop(pamilt_data):
    """PAMILTSource runs every iteration when early stopping is off."""
    y, M, _ = pamilt_data
    model = make_pamilt_source(iter_count=300, early_stop_flag=False, x_tol=np.inf).fit(y, M)

    assert len(model.getHistory()["x_hat"]) == 300


# --- PAMILTCorrection (OptimisationBilinear) --------------------------------------

def test_correction_stops_early_on_x_tolerance_and_skips_convergence_check(pamilt_data):
    """PAMILTCorrection stops on x_tol and then emits no ConvergenceWarning."""
    y, M, scale_factor = pamilt_data
    model = make_pamilt_correction(scale_factor, early_stop_flag=True, x_tol=np.inf,
                                   flag_check_convergence=True, convergence_limit_iter=20)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(y, M)

    assert len(model.getHistory()["x_hat"]) == 3
    assert not any(issubclass(w.category, ConvergenceWarning) for w in caught)


def test_correction_stops_early_on_kernel_tolerance(pamilt_data):
    """PAMILTCorrection stops on kernel_tol."""
    y, M, scale_factor = pamilt_data
    model = make_pamilt_correction(scale_factor, early_stop_flag=True, x_tol=0.0, kernel_tol=np.inf,
                                   x_mean_tol=0.0, flag_check_convergence=False)
    model.fit(y, M)

    assert len(model.getHistory()["h_hat"]) == 3


def test_correction_stops_early_on_mean_x_change(pamilt_data):
    """PAMILTCorrection stops on x_mean_tol once the averaging window is full."""
    y, M, scale_factor = pamilt_data
    window = 5
    model = make_pamilt_correction(scale_factor, early_stop_flag=True, x_tol=0.0, kernel_tol=0.0,
                                   x_mean_tol=np.inf, x_mean_window=window, flag_check_convergence=False)
    model.fit(y, M)

    # checks start at the third iteration; the window then needs `window` entries
    assert len(model.getHistory()["x_hat"]) == 2 + window


def test_correction_runs_all_iterations_without_early_stop(pamilt_data):
    """PAMILTCorrection runs every iteration when early stopping is off."""
    y, M, scale_factor = pamilt_data
    model = make_pamilt_correction(scale_factor, iter_count=30, early_stop_flag=False, x_tol=np.inf,
                                   flag_check_convergence=False)
    model.fit(y, M)

    assert len(model.getHistory()["x_hat"]) == 30
