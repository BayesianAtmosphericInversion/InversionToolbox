"""Optimisation-based bias-correction meta-estimators (wrap an OptimisationModelUserInterface model_inner).

Re-exported here so callers can write ``from models.bias_corr.optimisation_bias_corr import PAMILTCorrection``.
"""

from models.bias_corr.optimisation_bias_corr.optimisation_bilinear import OptimisationBilinear
from models.bias_corr.optimisation_bias_corr.pamilt_correction import PAMILTCorrection

__all__ = [
    "OptimisationBilinear",
    "PAMILTCorrection",
]
