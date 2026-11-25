"""
Scale-factor bookkeeping of PAMILT.

The models run in the space scaled by data_prep.scaleDataPAMILT; scale_factor maps
x_hat back to physical units in getFittedValues(), getHistory() and predict(), and
predict() takes the ORIGINAL (unscaled) SRS matrix.
"""

import numpy as np
import pytest

from model_factories import make_pamilt_source

from inversion_toolbox.general_utils import data_prep
from inversion_toolbox.models.bias_corr import PAMILTCorrection


@pytest.fixture(name="scaled")
def fixture_scaled(smooth_sparse_data):
    """Original and PAMILT-scaled data together with both scale factors."""
    y, M, _ = smooth_sparse_data
    y_scaled, M_scaled, scale_factor = data_prep.scaleDataPAMILT(y, M)
    y_scale_factor, _ = data_prep.getScalingFactorPAMILT(y, M)
    return y, M, y_scaled, M_scaled, scale_factor, y_scale_factor


def test_correction_reports_physical_units(scaled):
    """PAMILTCorrection accessors and predict() report physical units."""
    _, M, y_scaled, M_scaled, scale_factor, y_scale_factor = scaled
    inner = make_pamilt_source(iter_count=1)        # inner model stays in scaled space
    model = PAMILTCorrection(inner, scale_factor=scale_factor, iter_count=50, early_stop_flag=False,
                             flag_check_convergence=False, show_progress=False)
    model.fit(y_scaled, M_scaled)
    x_internal = model.x_hat.reshape(-1)             # scaled-space iterate, stored as (n,1)

    np.testing.assert_allclose(model.getFittedValues()[0], x_internal / scale_factor)
    np.testing.assert_allclose(model.getHistory()["x_hat"][-1], x_internal / scale_factor)
    # predicting on the original M reproduces the scaled-space fit in original units of y
    np.testing.assert_allclose(model.predict(M), y_scale_factor * (model.M_tilde @ x_internal))


def test_source_reports_physical_units(scaled):
    """PAMILTSource accessors report physical units."""
    _, M, y_scaled, M_scaled, scale_factor, y_scale_factor = scaled
    model = make_pamilt_source(scale_factor=scale_factor).fit(y_scaled, M_scaled)
    x_internal = model.x_hat.reshape(-1)             # scaled-space iterate, stored as (n,1)

    np.testing.assert_allclose(model.getFittedValues()[0], x_internal / scale_factor)
    np.testing.assert_allclose(model.getHistory()["x_hat"][-1], x_internal / scale_factor)
    np.testing.assert_allclose(model.predict(M), y_scale_factor * (M_scaled @ x_internal))


@pytest.mark.parametrize("scale_factor", [0, -1.0])
def test_non_positive_scale_factor_raises(scale_factor):
    """A scale_factor <= 0 is rejected by both PAMILT classes."""
    with pytest.raises(ValueError):
        make_pamilt_source(scale_factor=scale_factor)
    with pytest.raises(ValueError):
        PAMILTCorrection(make_pamilt_source(), scale_factor=scale_factor, show_progress=False)
