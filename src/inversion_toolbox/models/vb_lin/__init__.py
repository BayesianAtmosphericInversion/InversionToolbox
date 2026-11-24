"""Variational Bayes linear models: Ridge, Sparse, LS-APC.

Re-exported here so callers can write ``from inversion_toolbox.models.vb_lin import Sparse``
instead of ``from inversion_toolbox.models.vb_lin.sparse import Sparse``.
"""

from inversion_toolbox.models.vb_lin.ridge import Ridge
from inversion_toolbox.models.vb_lin.sparse import Sparse
from inversion_toolbox.models.vb_lin.lsapc import LSAPC

__all__ = ["Ridge", "Sparse", "LSAPC"]
