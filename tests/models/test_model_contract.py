"""
Public contract shared by every linear model: fit/predict/getFittedValues/getHistory/rmse.

Parametrised over all leaf models (VB, Gibbs, PAMILTSource), each fitted on data whose
source matches its prior (model_factories.PRIOR_DATA). TrueReleaseModel is checked
separately as it has a different constructor and no history.
"""

import numpy as np
import pytest

from model_factories import ALL_FACTORIES, PRIOR_DATA
from inversion_toolbox.models.true_release_model import TrueReleaseModel


@pytest.fixture(name="case", params=list(ALL_FACTORIES))
def fixture_case(request):
    """(factory, (y, M, x_true)) for one model and its prior-matched data."""
    name = request.param
    factory = ALL_FACTORIES[name]

    def quiet_factory(**kw):
        # convergence is not what these tests are about -- keep its warnings out of the report
        return factory(**{"flag_check_convergence": False, **kw})

    return quiet_factory, request.getfixturevalue(PRIOR_DATA[name])


def test_fit_returns_self(case):
    """fit() returns self."""
    factory, (y, M, _) = case
    model = factory()
    assert model.fit(y, M) is model


def test_accessors_raise_before_fit(case):
    """Accessors raise ValueError before fit()."""
    factory, (y, M, _) = case
    model = factory()

    with pytest.raises(ValueError):
        model.getFittedValues()
    with pytest.raises(ValueError):
        model.predict(M)
    with pytest.raises(ValueError):
        model.rmse(y, M)
    with pytest.raises(ValueError):
        model.getHistory()


def test_fitted_value_shapes(case):
    """Fitted values and predictions have the documented shapes."""
    factory, (y, M, _) = case
    p, n = M.shape
    model = factory().fit(y, M)

    x_hat, sigma_x_hat, third = model.getFittedValues()

    assert x_hat.shape == (n,)
    assert sigma_x_hat.shape == (n, n)
    assert np.isscalar(third) or np.ndim(third) == 0
    assert model.predict(M).shape == (p,)


def test_history_has_one_entry_per_iteration(case):
    """History stores one x_hat per iteration."""
    factory, (y, M, _) = case
    model = factory().fit(y, M)

    history = model.getHistory()

    assert len(history["x_hat"]) == model._iter_count
    assert all(entry.reshape(-1).shape == (M.shape[1],) for entry in history["x_hat"])


def test_getHistory_raises_without_history_generation(case):
    """getHistory() raises ValueError when generate_history=False."""
    factory, (y, M, _) = case
    model = factory(generate_history=False).fit(y, M)

    with pytest.raises(ValueError):
        model.getHistory()


def test_rmse_matches_manual_computation(case):
    """rmse() matches the RMSE computed from predict()."""
    factory, (y, M, _) = case
    model = factory().fit(y, M)

    manual = np.sqrt(np.mean((y - model.predict(M)) ** 2))

    assert np.isclose(model.rmse(y, M), manual)


# --- TrueReleaseModel -------------------------------------------------------------

def test_true_release_model_contract(dense_data):
    """TrueReleaseModel follows the public contract and keeps x fixed to x_true."""
    y, M, x_true = dense_data
    model = TrueReleaseModel(x_true)

    with pytest.raises(ValueError):
        model.getFittedValues()

    assert model.fit(y, M) is model

    x_hat, sigma_x_hat, omega_hat = model.getFittedValues()
    np.testing.assert_array_equal(x_hat, x_true)
    np.testing.assert_array_equal(sigma_x_hat, np.zeros((M.shape[1], M.shape[1])))
    assert omega_hat > 0
    np.testing.assert_allclose(model.predict(M), M @ x_true)
    # TrueReleaseModel never tracks history
    with pytest.raises(ValueError):
        model.getHistory()


def test_true_release_model_rejects_shape_mismatch(dense_data):
    """A ground truth of the wrong length raises ValueError."""
    y, M, x_true = dense_data

    with pytest.raises(ValueError):
        TrueReleaseModel(x_true[:-1]).fit(y, M)
