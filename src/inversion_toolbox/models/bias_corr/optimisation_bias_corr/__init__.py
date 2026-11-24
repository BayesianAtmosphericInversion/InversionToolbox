"""Optimisation-based bias-correction meta-estimators (wrap an OptimisationModelUserInterface model_inner).

Re-exported here so callers can write ``from inversion_toolbox.models.bias_corr.optimisation_bias_corr import PAMILTCorrection``.
"""

from inversion_toolbox.models.bias_corr.optimisation_bias_corr.optimisation_bilinear import OptimisationBilinear
from inversion_toolbox.models.bias_corr.optimisation_bias_corr.pamilt_correction import PAMILTCorrection

__all__ = [
    "OptimisationBilinear",
    "PAMILTCorrection",
]
