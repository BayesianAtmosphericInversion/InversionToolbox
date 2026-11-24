"""Bias-correction meta-estimators.

Layout:
    general_bilinear_model.py  -- BilinearModelUserInterface (root interface of the family)
    bayesian_bias_corr/        -- BayesianBilinear, ElasticBilinearModel, ElasticGPBilinearModel
    optimisation_bias_corr/    -- OptimisationBilinear, PAMILTCorrection

Re-exported here so callers can write ``from inversion_toolbox.models.bias_corr import PAMILTCorrection``
instead of ``from inversion_toolbox.models.bias_corr.optimisation_bias_corr.pamilt_correction import PAMILTCorrection``.
"""

from inversion_toolbox.models.bias_corr.general_bilinear_model import BilinearModelUserInterface
from inversion_toolbox.models.bias_corr.bayesian_bias_corr import (
    BayesianBilinear,
    ElasticBilinearModel,
    ElasticGPBilinearModel,
)
from inversion_toolbox.models.bias_corr.optimisation_bias_corr import (
    OptimisationBilinear,
    PAMILTCorrection,
)

__all__ = [
    "BilinearModelUserInterface",
    "BayesianBilinear",
    "ElasticBilinearModel",
    "ElasticGPBilinearModel",
    "OptimisationBilinear",
    "PAMILTCorrection",
]
