"""
Positivity constraint: with positivity=True no estimate may be negative, even when
the unconstrained solution has negative entries.
"""

import numpy as np
import pytest

from model_factories import VB_FACTORIES, GIBBS_FACTORIES, make_pamilt_source

from inversion_toolbox.general_utils import data_generation_test_only as data_gen


@pytest.fixture(name="data_with_negative_source")
def fixture_data_with_negative_source():
    """y = M x_true where x_true has negative entries (unconstrained fit goes negative)."""
    rng = np.random.default_rng(11)
    M, _ = data_gen.generateSRS(rng, (60, 6))
    x_true = np.array([5.0, -3.0, 8.0, -1.0, 4.0, 2.0])
    return M @ x_true, M, x_true


@pytest.mark.parametrize("factory", VB_FACTORIES.values(), ids=VB_FACTORIES.keys())
def test_vb_positivity(factory, data_with_negative_source):
    """VB estimates and their history stay non-negative."""
    y, M, _ = data_with_negative_source
    model = factory(positivity=True, flag_check_convergence=False).fit(y, M)

    assert np.all(model.getFittedValues()[0] >= 0)
    assert all(np.all(x >= 0) for x in model.getHistory()["x_hat"])


@pytest.mark.parametrize("factory", GIBBS_FACTORIES.values(), ids=GIBBS_FACTORIES.keys())
def test_gibbs_positivity_holds_for_every_sample(factory, data_with_negative_source):
    """Every Gibbs sample stays non-negative."""
    y, M, _ = data_with_negative_source
    model = factory(positivity=True, flag_check_convergence=False).fit(y, M)

    x_samples, _ = model.getFittedSamples()

    assert np.all(np.array(x_samples) >= 0)


def test_pamilt_source_positivity(data_with_negative_source):
    """The PAMILTSource estimate stays non-negative."""
    y, M, _ = data_with_negative_source
    model = make_pamilt_source(positivity=True, iter_count=500).fit(y, M)

    assert np.all(model.getFittedValues()[0] >= 0)
