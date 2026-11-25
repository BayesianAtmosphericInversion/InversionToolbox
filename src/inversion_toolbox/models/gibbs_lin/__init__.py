"""Gibbs sampling linear models: Ridge, Sparse, LS-APC (+ shared base).

Re-exported here so callers can write ``from inversion_toolbox.models.gibbs_lin import GibbsSparse``
instead of ``from inversion_toolbox.models.gibbs_lin.gibbs_sparse import GibbsSparse``.
"""

from inversion_toolbox.models.gibbs_lin.gibbs_linear_bayesian import GibbsLinearBayesian
from inversion_toolbox.models.gibbs_lin.gibbs_ridge import GibbsRidge
from inversion_toolbox.models.gibbs_lin.gibbs_sparse import GibbsSparse
from inversion_toolbox.models.gibbs_lin.gibbs_lsapc import GibbsLSAPC

__all__ = ["GibbsLinearBayesian", "GibbsRidge", "GibbsSparse", "GibbsLSAPC"]
