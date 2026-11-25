"""
Validation of index_L (ElasticBilinearModel): it must be a p x p strictly
lower-triangular 0/1 matrix (zeros on and above the diagonal).
"""

import numpy as np
import pytest

from inversion_toolbox.models.bias_corr import ElasticBilinearModel
from inversion_toolbox.models.true_release_model import TrueReleaseModel


def fit_with_index_L(biased_data, index_L):
    """Fit a short ElasticBilinearModel(TrueReleaseModel) run with the given index_L."""
    y, M, Mh, Mv, Mt, x_true = biased_data
    model = ElasticBilinearModel(TrueReleaseModel(x_true), iter_count=2, index_L=index_L,
                                 flag_check_convergence=False, show_progress=False)
    return model.fit(y, M, Mh, Mv, Mt)


def upper_entry(p):
    """p x p zero matrix with one entry above the diagonal."""
    index_L = np.zeros((p, p))
    index_L[0, 1] = 1
    return index_L


INVALID = {
    "entry_above_diagonal": upper_entry,
    "nonzero_diagonal": np.eye,
    "not_square": lambda p: np.zeros((p, p - 1)),
    "size_mismatch_with_p": lambda p: np.zeros((p - 1, p - 1)),
    "three_dimensional": lambda p: np.zeros((p, p, 1)),
}


@pytest.mark.parametrize("make_index_L", INVALID.values(), ids=INVALID.keys())
def test_invalid_index_L_raises(make_index_L, biased_data):
    """Every malformed index_L raises ValueError."""
    p = biased_data[1].shape[0]

    with pytest.raises(ValueError):
        fit_with_index_L(biased_data, make_index_L(p))


def test_valid_strictly_lower_index_L_fits(biased_data):
    """A strictly lower-triangular index_L fits and is not modified."""
    p = biased_data[1].shape[0]
    # each measurement linked to its predecessor (a chain topology)
    index_L = np.eye(p, k=-1)

    model = fit_with_index_L(biased_data, index_L)

    assert all(np.all(np.isfinite(h)) for h in model.getFittedValues()[3])
    # the user's input is never modified, so fit() can be called repeatedly
    np.testing.assert_array_equal(index_L, np.eye(p, k=-1))


def test_missing_index_L_warns_about_missing_topology(biased_data):
    """Omitting index_L warns that no topology was passed."""
    with pytest.warns(UserWarning, match="index_L was not passed"):
        fit_with_index_L(biased_data, None)
