# Bias correction

An atmospheric transport model has systematic errors: the simulated plume can be shifted in space or time against
the real one, so `M` itself is biased. The bias-correction models estimate a corrected matrix `M_tilde` together with
the source term:

- {class}`~inversion_toolbox.models.bias_corr.ElasticBilinearModel` and
  {class}`~inversion_toolbox.models.bias_corr.ElasticGPBilinearModel` correct horizontal, vertical and temporal
  shifts per measurement, `M_tilde = M + diag(h_h) Mh + diag(h_v) Mv + diag(h_t) Mt`, where `Mh`, `Mv`, `Mt` describe
  how the SRS changes under such shifts;
- {class}`~inversion_toolbox.models.bias_corr.PAMILTCorrection` (PAMILT) scales each measurement by one coefficient,
  `M_tilde = diag(h) M`.

## The wrapper pattern

A bias-correction model wraps another model, `model_inner`, which estimates `x`. Each outer iteration fits the inner
model on the current `M_tilde`, then updates the corrections. The first outer iteration fits the inner model from
scratch; every later one continues from its current estimate, so the inner model needs only a few iterations per
outer iteration: `reduced_iter_count_IM` sets that number (and `reduced_warmup_IM` the warmup of a Gibbs inner
model, which must stay smaller).

Construct the inner model with `flag_check_convergence=False`, otherwise it checks its own convergence, and warns,
in every outer iteration; the convergence of the whole fit is checked by the wrapper.

## ElasticBilinearModel

The corrections of related measurements (e.g. close stations with overlapping sampling windows) are coupled through a
lower triangular matrix `L`, whose active elements are given by the topology `index_L`: a `(p, p)` matrix with 1 for
coupled pairs strictly below the diagonal and 0 elsewhere. Without `index_L` the corrections are independent
(a warning is issued). {doc}`../examples/notebooks/04a-walkthrough_ETEX_bilinear` builds `index_L` from the station
distances and time windows of ETEX.

```python
from inversion_toolbox.general_utils.data_prep import scaleDataVB
from inversion_toolbox.models.vb_lin import LSAPC
from inversion_toolbox.models.bias_corr import ElasticBilinearModel

y_orig, M_orig, Mh_orig, Mv_orig, Mt_orig = y.copy(), M.copy(), Mh.copy(), Mv.copy(), Mt.copy()
y, M, Mh, Mv, Mt = scaleDataVB(y, M, Mh, Mv, Mt)

inner = LSAPC(positivity=True, flag_check_convergence=False, show_progress=False)
model = ElasticBilinearModel(inner, index_L=index_L, iter_count=150, reduced_iter_count_IM=5)
model.fit(y, M, Mh, Mv, Mt)

x_hat, sigma_x_hat, omega_hat, (h_h, h_v, h_t) = model.getFittedValues()
y_predict = model.predict(M_orig, Mh_orig, Mv_orig, Mt_orig)
```

The corrections are truncated to `[-range_interval_constant, +range_interval_constant]` (default 1.1).
{func}`~inversion_toolbox.general_utils.viz_tools.plot_bias_corrections` plots them.

## ElasticGPBilinearModel

The corrections get Gaussian Process priors over the measurement coordinates, with one length-scale and one
output-scale per axis (`l_h`, `l_v`, `l_t`, `sig_h`, `sig_v`, `sig_t`, all positive). `fit()` additionally takes the
coordinates of the measurements, `train_coordinates` `(p, 4)` (longitude, latitude, start and end of the
measurement), and the grid spacing `shvt` `(s_h, s_v, s_t)`, which converts the normalized corrections to real units:

```python
import numpy as np
from inversion_toolbox.models.bias_corr import ElasticGPBilinearModel

inner = LSAPC(positivity=True, flag_check_convergence=False, show_progress=False)
model = ElasticGPBilinearModel(inner, l_h=1.0, l_v=1.0, l_t=2.0, sig_h=0.009, sig_v=0.009, sig_t=0.009,
                               iter_count=150, reduced_iter_count_IM=1, reduced_warmup_IM=None)
model.fit(y, M, Mh, Mv, Mt, train_coordinates=coords, shvt=np.array([0.5, 0.5, 3.0]))

h_h, h_v, h_t = model.getRealFittedBiasCorrections()     # in real units (multiplied by shvt)
```

`reduced_warmup_IM` defaults to 50, a value meant for a Gibbs inner model; set it to `None` for a Variational Bayes
inner model.
Because the corrections are a Gaussian Process, they can also be predicted at new locations and times, e.g. on a grid
for a map: `preparePredictionCoordinates()` builds the grid, `predictBc()` predicts the corrections on it, and
{func}`~inversion_toolbox.general_utils.viz_tools.plot_predicted_shifts` draws them. `detectLargestCorrections()`
lists the measurements with the largest corrections. The length-scales and output-scales can be chosen with an
L-curve, see {func}`~inversion_toolbox.general_utils.viz_tools.multi_L_curve_labeled` and
`scripts/generate_l_curve_data.py`.

## PAMILT

The full PAMILT method is {class}`~inversion_toolbox.models.optimisation.PAMILTSource` (the update of `x`) inside
{class}`~inversion_toolbox.models.bias_corr.PAMILTCorrection` (the update of `h`). It needs no extra matrices. Pass the
`scaleDataPAMILT` factor to `PAMILTCorrection` only; the inner model runs in the scaled space (`scale_factor=1`):

```python
from inversion_toolbox.general_utils.data_prep import scaleDataPAMILT, lambdaGCVPAMILT
from inversion_toolbox.models.optimisation import PAMILTSource
from inversion_toolbox.models.bias_corr import PAMILTCorrection

y_PAMILT, M_PAMILT, scale_factor = scaleDataPAMILT(y_orig, M_orig)   # from the unscaled data
lambda_reg = lambdaGCVPAMILT(y_PAMILT, M_PAMILT)

inner = PAMILTSource(lambda_reg=lambda_reg, iter_count=1, scale_factor=1, positivity=True)
model = PAMILTCorrection(model_inner=inner, iter_count=50000, scale_factor=scale_factor)
model.fit(y_PAMILT, M_PAMILT)

x_hat, h_hat = model.getFittedValues()
y_predict = model.predict(M_orig)     # ORIGINAL (unscaled) M
```

`PAMILTCorrection` stops early by default (`early_stop_flag=True`) once `x_hat` or `h_hat` stop changing.

## Choosing a model

From the runs on ETEX in {doc}`../examples/notebooks/04a-walkthrough_ETEX_bilinear` (Elastic models) and
{doc}`../examples/notebooks/04b-walkthrough_ETEX_PAMILT` (PAMILT):

| | ElasticBilinearModel | ElasticGPBilinearModel | PAMILT |
|---|---|---|---|
| Extra matrices `Mh`, `Mv`, `Mt` | needed | needed | not needed |
| Key settings | `index_L`; `l_0` and `v_0` of the inner LS-APC | `l_*` and `sig_*` | `lambda_reg`, `step_scale_x`, `alpha`, `center_c` |
| Tuning effort | low: rough values of `l_0` (0, -0.5, -1.0) are enough | high: the scales need a search (L-curve) | high: the GCV value of `lambda_reg` is only a starting point |
| Predicts corrections at new locations | no | yes | no |
