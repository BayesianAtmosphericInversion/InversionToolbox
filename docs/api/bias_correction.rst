Bias-correction models
======================

Wrappers that correct systematic errors of the SRS matrix while fitting an inner model
(``model_inner``), ``inversion_toolbox.models.bias_corr``.

.. currentmodule:: inversion_toolbox.models.bias_corr

Bayesian bias correction, wrapping a Variational Bayes or Gibbs model:

.. autosummary::
   :toctree: generated
   :nosignatures:

   ElasticBilinearModel
   ElasticGPBilinearModel

Optimisation bias correction, wrapping an optimisation model such as :class:`~inversion_toolbox.models.optimisation.PAMILTSource`:

.. autosummary::
   :toctree: generated
   :nosignatures:

   PAMILTCorrection

Base classes of the family:

.. autosummary::
   :toctree: generated
   :nosignatures:

   BilinearModelUserInterface
   BayesianBilinear
   OptimisationBilinear
