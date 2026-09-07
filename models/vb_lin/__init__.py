"""Variational Bayes linear models: Ridge, Sparse, LS-APC.

Re-exported here so callers can write ``from models.vb_lin import Sparse``
instead of ``from models.vb_lin.Sparse import Sparse``.
"""

from models.vb_lin.Ridge import Ridge
from models.vb_lin.Sparse import Sparse
from models.vb_lin.LSAPC import LSAPC

__all__ = ["Ridge", "Sparse", "LSAPC"]
