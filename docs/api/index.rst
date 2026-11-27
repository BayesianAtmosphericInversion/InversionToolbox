API reference
=============

The models are grouped by family. Every model follows the interface of :doc:`base`:
``fit()`` returns the model itself, the estimates are read with ``getFittedValues()`` /
``getHistory()`` and ``predict()`` returns the predicted measurements.

.. toctree::
   :maxdepth: 1

   vb
   gibbs
   optimisation
   bias_correction
   base
   utilities
