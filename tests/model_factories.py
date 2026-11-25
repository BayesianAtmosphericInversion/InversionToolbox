"""
Model factories shared across test modules.

Each factory takes keyword overrides, so a test can change one parameter while
keeping small, quiet (no progress bar) defaults everywhere else.
"""

from inversion_toolbox.models.vb_lin import Ridge, Sparse, LSAPC
from inversion_toolbox.models.gibbs_lin import GibbsRidge, GibbsSparse, GibbsLSAPC
from inversion_toolbox.models.optimisation import PAMILTSource


def make_ridge(**kw):
    """Ridge with quiet test defaults."""
    return Ridge(**{"iter_count": 100, "show_progress": False, **kw})


def make_sparse(**kw):
    """Sparse with quiet test defaults."""
    return Sparse(**{"iter_count": 100, "show_progress": False, **kw})


def make_lsapc(**kw):
    """LSAPC with quiet test defaults."""
    return LSAPC(**{"iter_count": 100, "show_progress": False, **kw})


def make_gibbs_ridge(**kw):
    """GibbsRidge with quiet, seeded test defaults."""
    return GibbsRidge(**{"iter_count": 300, "warmup": 100, "seed": 1, "show_progress": False, **kw})


def make_gibbs_sparse(**kw):
    """GibbsSparse with quiet, seeded test defaults."""
    return GibbsSparse(**{"iter_count": 300, "warmup": 100, "seed": 1, "show_progress": False, **kw})


def make_gibbs_lsapc(**kw):
    """GibbsLSAPC with quiet, seeded test defaults."""
    return GibbsLSAPC(**{"iter_count": 300, "warmup": 100, "seed": 1, "show_progress": False, **kw})


def make_pamilt_source(**kw):
    """PAMILTSource with quiet test defaults."""
    return PAMILTSource(**{"lambda_reg": 1e-3, "scale_factor": 1, "iter_count": 200,
                           "show_progress": False, **kw})


PRIOR_DATA = {
    "Ridge": "low_norm_data",
    "Sparse": "sparse_data",
    "LSAPC": "smooth_sparse_data",
    "GibbsRidge": "low_norm_data",
    "GibbsSparse": "sparse_data",
    "GibbsLSAPC": "smooth_sparse_data",
    "PAMILTSource": "smooth_sparse_data",
}
"""Name of the conftest data fixture whose source x_true matches each model's prior."""


VB_FACTORIES = {"Ridge": make_ridge, "Sparse": make_sparse, "LSAPC": make_lsapc}
GIBBS_FACTORIES = {"GibbsRidge": make_gibbs_ridge, "GibbsSparse": make_gibbs_sparse,
                   "GibbsLSAPC": make_gibbs_lsapc}
BAYESIAN_FACTORIES = {**VB_FACTORIES, **GIBBS_FACTORIES}
ALL_FACTORIES = {**BAYESIAN_FACTORIES, "PAMILTSource": make_pamilt_source}
