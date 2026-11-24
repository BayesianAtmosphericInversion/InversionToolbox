"""
Convergence warnings (ConvergenceWarning) emitted at the end of fit().

The check only warns, it never stops the loop. It is skipped (with its own warning)
when the check window could not be filled during the call.
"""

import warnings

import numpy as np
import pytest

from inversion_toolbox.models.general_model import ConvergenceWarning
from model_factories import make_ridge, make_gibbs_sparse, make_pamilt_source


def convergence_warnings_of(func):
    """Run func() and return the ConvergenceWarning messages it emitted."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        func()
    return [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]


def test_too_few_iterations_warns(low_norm_data):
    y, M, _ = low_norm_data
    model = make_ridge(iter_count=3, convergence_limit_iter=3)

    messages = convergence_warnings_of(lambda: model.fit(y, M))

    assert any(m.startswith("Not converged") for m in messages)


def test_long_run_does_not_warn(low_norm_data):
    y, M, _ = low_norm_data
    model = make_ridge(iter_count=500, convergence_limit_iter=20)

    assert convergence_warnings_of(lambda: model.fit(y, M)) == []


def test_disabled_check_does_not_warn(low_norm_data):
    y, M, _ = low_norm_data
    model = make_ridge(iter_count=3, convergence_limit_iter=3, flag_check_convergence=False)

    assert convergence_warnings_of(lambda: model.fit(y, M)) == []


def test_vb_warns_when_check_window_cannot_be_filled(low_norm_data):
    y, M, _ = low_norm_data
    model = make_ridge(iter_count=30, convergence_limit_iter=20)
    # bias-correction wrappers shorten the inner loop after construction
    model._iter_count = 5

    messages = convergence_warnings_of(lambda: model.fit(y, M))

    assert any(m.startswith("Skipping convergence check") for m in messages)


def test_gibbs_warns_when_check_window_cannot_be_filled(sparse_data):
    y, M, _ = sparse_data
    model = make_gibbs_sparse(iter_count=300, warmup=100, convergence_limit_iter=20)
    model._iter_count = 110      # only 10 post-warmup samples < window of 20

    messages = convergence_warnings_of(lambda: model.fit(y, M))

    assert any(m.startswith("Skipping convergence check") for m in messages)


def test_optimisation_warns_when_early_stop_prevents_check(smooth_sparse_data):
    y, M, _ = smooth_sparse_data
    model = make_pamilt_source(iter_count=1000, flag_check_convergence=True, convergence_limit_iter=20,
                               early_stop_flag=True, x_tol=np.inf)

    messages = convergence_warnings_of(lambda: model.fit(y, M))

    assert len(model.getHistory()["x_hat"]) < 1000
    assert any(m.startswith("Skipping convergence check") for m in messages)


def test_optimisation_short_run_warns(smooth_sparse_data):
    y, M, _ = smooth_sparse_data
    model = make_pamilt_source(iter_count=20, flag_check_convergence=True, convergence_limit_iter=20)

    messages = convergence_warnings_of(lambda: model.fit(y, M))

    assert any(m.startswith("Not converged") for m in messages)
