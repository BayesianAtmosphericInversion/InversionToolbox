"""
Second moment of the bias-corrected SRS matrix, E[M_tilde^T M_tilde] (_update_Mtilde).

With M_tilde = M + diag(h_h) Mh + diag(h_v) Mv + diag(h_t) Mt:
    - if the corrections h have zero variance, MTM_tilde == M_tilde^T M_tilde,
    - posterior variance var(h) adds exactly  sum_axis  M_axis^T diag(var) M_axis.
"""

import numpy as np
import pytest

from inversion_toolbox.models.bias_corr import ElasticBilinearModel, ElasticGPBilinearModel


P, N = 12, 5


@pytest.fixture(name="matrices")
def fixture_matrices():
    """Random SRS matrices, mean corrections and correction variances."""
    rng = np.random.default_rng(0)
    M, Mh, Mv, Mt = (rng.random((P, N)) for _ in range(4))
    hh, hv, ht = (rng.normal(scale=0.2, size=P) for _ in range(3))
    var_h, var_v, var_t = (rng.random(P) * 0.05 for _ in range(3))
    return M, (Mh, Mv, Mt), (hh, hv, ht), (var_h, var_v, var_t)


def expected_mean_part(M, axes, hs):
    """M_tilde built from the mean corrections and its product M_tilde^T M_tilde."""
    M_tilde = M + sum(h.reshape(-1, 1) * M_axis for h, M_axis in zip(hs, axes))
    return M_tilde, M_tilde.T @ M_tilde


def variance_part(axes, variances):
    """Contribution of the correction variances to E[M_tilde^T M_tilde]."""
    return sum(M_axis.T @ np.diag(var) @ M_axis for M_axis, var in zip(axes, variances))


def set_mean_corrections(model, M, axes, hs):
    """Set the SRS matrices and the mean-correction products on the model."""
    model.M = M
    model.Mh, model.Mv, model.Mt = axes
    model.HhMh_hat, model.HvMv_hat, model.HtMt_hat = (h.reshape(-1, 1) * M_axis for h, M_axis in zip(hs, axes))


def elastic_model(M, axes, hs, variances):
    """ElasticBilinearModel stores the full second moment E[h h^T] of each correction."""
    model = ElasticBilinearModel(model_inner=None, show_progress=False)
    set_mean_corrections(model, M, axes, hs)
    model.hhhh_hat, model.hvhv_hat, model.htht_hat = (np.outer(h, h) + np.diag(var) for h, var in zip(hs, variances))
    return model


def elastic_gp_model(M, axes, hs, variances):
    """ElasticGPBilinearModel stores only the diagonal of E[h h^T]."""
    model = ElasticGPBilinearModel(model_inner=None, l_h=1.0, l_v=1.0, l_t=1.0,
                                   sig_h=1.0, sig_v=1.0, sig_t=1.0, show_progress=False)
    set_mean_corrections(model, M, axes, hs)
    model.diag_hhhh_hat, model.diag_hvhv_hat, model.diag_htht_hat = (h ** 2 + var for h, var in zip(hs, variances))
    return model


BUILDERS = {"Elastic": elastic_model, "ElasticGP": elastic_gp_model}


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS.keys())
def test_zero_variance_gives_plain_product(build, matrices):
    """With zero variance, MTM_tilde equals M_tilde^T M_tilde."""
    M, axes, hs, variances = matrices
    zero_variances = tuple(np.zeros(P) for _ in variances)
    model = build(M, axes, hs, zero_variances)

    model._update_Mtilde()

    M_tilde, MTM = expected_mean_part(M, axes, hs)
    np.testing.assert_allclose(model.M_tilde, M_tilde)
    np.testing.assert_allclose(model.MTM_tilde, MTM)


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS.keys())
def test_variance_adds_weighted_gram_matrices(build, matrices):
    """Correction variance adds sum_axis M_axis^T diag(var) M_axis."""
    M, axes, hs, variances = matrices
    model = build(M, axes, hs, variances)

    model._update_Mtilde()

    _, MTM = expected_mean_part(M, axes, hs)
    np.testing.assert_allclose(model.MTM_tilde, MTM + variance_part(axes, variances))
