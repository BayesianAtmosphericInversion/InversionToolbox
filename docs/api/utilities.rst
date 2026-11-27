Utilities
=========

Data preparation
----------------

.. currentmodule:: inversion_toolbox.general_utils.data_prep

.. autosummary::
   :toctree: generated
   :nosignatures:

   scaleDataVB
   getScalingFactorVB
   scaleDataGibbs
   getScalingFactorGibbs
   scaleDataPAMILT
   getScalingFactorPAMILT
   lambdaGCVPAMILT
   dropZeroColumns
   restoreZeroColumns
   subtractBackgroundMeasurements
   whiteningMeasurementsObservationErr

Visualisation
-------------

.. currentmodule:: inversion_toolbox.general_utils.viz_tools

.. autosummary::
   :toctree: generated
   :nosignatures:

   calculate_metrics
   print_metrics
   print_and_calculate_metrics
   plot_bayesian
   plot_pamilt
   plot_gcv
   plot_bias_corrections
   plot_predicted_shifts
   multi_L_curve
   multi_L_curve_labeled

Loading FLEXPART output
-----------------------

.. currentmodule:: inversion_toolbox.general_utils.load_flexpart

.. autosummary::
   :toctree: generated
   :nosignatures:

   loadFlexpartSRS

Synthetic data
--------------

.. currentmodule:: inversion_toolbox.general_utils.data_generation_test_only

.. autosummary::
   :toctree: generated
   :nosignatures:

   generateData
   generateBiasedData
   generateGroundTruth
   generateSRS
   generateBiasedSRS
   generateMeasurements

Model utilities
---------------

Model-agnostic mathematics shared by the models: truncated normal moments, covariance clipping,
total-variation operators, Generalized Cross-Validation and distance matrices.

.. currentmodule:: inversion_toolbox.models.model_utils

.. autosummary::
   :toctree: generated
   :nosignatures:

   translateMomentsNormalToTruncatedNormalVector
   normalToPositive
   clipCovarianceDiag
   positivitySigmaCorrection
   truncnormSampling
   calculateBounds
   trimZerosMat
   trimZerosMatAndPsi
   expandTrimmedMat
   precomputeActiveIndexes
   gradFwd
   gradAdj
   csvd
   gcvfun
   gcv
   recoverGCVLambdas
   intDistanceBroad
   intervalDistanceMatrix
   distanceMatrix
   MinMaxScaler
