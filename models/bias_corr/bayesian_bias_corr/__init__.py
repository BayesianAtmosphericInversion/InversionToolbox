"""Bayesian bias-correction meta-estimators (wrap a BayesianModelUserInterface model_inner).

Re-exported here so callers can write ``from models.bias_corr.bayesian_bias_corr import ElasticBilinearModel``.
"""

from models.bias_corr.bayesian_bias_corr.bayesian_bilinear import BayesianBilinear
from models.bias_corr.bayesian_bias_corr.elastic_bilinear_model import ElasticBilinearModel
from models.bias_corr.bayesian_bias_corr.elastic_gp_bilinear_model import ElasticGPBilinearModel

__all__ = [
    "BayesianBilinear",
    "ElasticBilinearModel",
    "ElasticGPBilinearModel",
]
