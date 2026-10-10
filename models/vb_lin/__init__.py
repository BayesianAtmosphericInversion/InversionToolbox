"""Variational Bayes linear models: Ridge, Sparse, LS-APC.

Re-exported here so callers can write ``from models.vb_lin import Sparse``
instead of ``from models.vb_lin.sparse import Sparse``.
"""

from models.vb_lin.ridge import Ridge
from models.vb_lin.sparse import Sparse
from models.vb_lin.lsapc import LSAPC

__all__ = ["Ridge", "Sparse", "LSAPC"]
