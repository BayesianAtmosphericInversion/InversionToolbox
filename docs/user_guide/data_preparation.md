# Data preparation

The functions in {doc}`data_prep <../api/utilities>` prepare `y` and `M` before fitting. The usual order is:

1. subtract the background from the measurements,
2. optionally whiten with the observation-error covariance,
3. scale `y` and `M` with the scaling function of the model family.

Keep a copy of the original-scale data (`y_orig`, `M_orig`) before scaling. The models are fitted on the scaled data,
but predictions are made with `M_orig` and compared with `y_orig`.

## Background and whitening

{func}`~inversion_toolbox.general_utils.data_prep.subtractBackgroundMeasurements` returns `y - y_bg`; do it before
scaling. {func}`~inversion_toolbox.general_utils.data_prep.whiteningMeasurementsObservationErr` multiplies both `y`
and `M` by the inverse Cholesky factor of the observation-error covariance `R_obs`, so `x` keeps its scale:

```python
from inversion_toolbox.general_utils.data_prep import subtractBackgroundMeasurements, whiteningMeasurementsObservationErr

y = subtractBackgroundMeasurements(y, y_bg)
y, M = whiteningMeasurementsObservationErr(y, M, R_obs)   # R_obs: (p, p) covariance
```

## Scaling

Each model family expects its own scaling:

| Models | Function | Scaling |
|---|---|---|
| Variational Bayes, Bayesian bias correction | {func}`~inversion_toolbox.general_utils.data_prep.scaleDataVB` | `y` and `M` divided by `max(y)` |
| Gibbs sampling | {func}`~inversion_toolbox.general_utils.data_prep.scaleDataGibbs` | `y` and `M` divided by the largest column norm of `M` |
| PAMILT (PAMILTSource, PAMILTCorrection) | {func}`~inversion_toolbox.general_utils.data_prep.scaleDataPAMILT` | `y` divided by `max(abs(y))`, then `M` scaled so that its largest absolute entry is 1 |

`scaleDataVB` and `scaleDataGibbs` divide `y` and `M` by the same factor, so the estimate of `x` is already in the
original units and `predict(M_orig)` is directly comparable with `y_orig`. Further matrices with the same layout as
`M`, such as the correction matrices of the bias-correction models, are passed as extra arguments and scaled by the
same factor:

```python
from inversion_toolbox.general_utils.data_prep import scaleDataVB

y_orig, M_orig, Mh_orig, Mv_orig, Mt_orig = y.copy(), M.copy(), Mh.copy(), Mv.copy(), Mt.copy()
y, M, Mh, Mv, Mt = scaleDataVB(y, M, Mh, Mv, Mt)
```

`scaleDataPAMILT` changes the scale of `x` as well, and returns the factor needed to map it back. Pass that factor as
`scale_factor` to the model; `getFittedValues()`, `getHistory()` and `predict()` then work in the original units.
{func}`~inversion_toolbox.general_utils.data_prep.lambdaGCVPAMILT` selects the regularization weight by Generalized
Cross-Validation:

```python
from inversion_toolbox.general_utils.data_prep import scaleDataPAMILT, lambdaGCVPAMILT
from inversion_toolbox.models.optimisation import PAMILTSource

y_PAMILT, M_PAMILT, scale_factor = scaleDataPAMILT(y, M)
lambda_reg = lambdaGCVPAMILT(y_PAMILT, M_PAMILT)

model = PAMILTSource(lambda_reg=lambda_reg, scale_factor=scale_factor, positivity=True).fit(y_PAMILT, M_PAMILT)
x_hat, _, _ = model.getFittedValues()   # in the original units
y_predict = model.predict(M_orig)       # with the ORIGINAL (unscaled) M
```

The factors themselves are returned by
{func}`~inversion_toolbox.general_utils.data_prep.getScalingFactorVB`,
{func}`~inversion_toolbox.general_utils.data_prep.getScalingFactorGibbs` and
{func}`~inversion_toolbox.general_utils.data_prep.getScalingFactorPAMILT`.

## Zero columns

Source elements to which no measurement is sensitive (all-zero columns of `M`) cannot be estimated from the data,
and they make Gibbs sampling unstable. {func}`~inversion_toolbox.general_utils.data_prep.dropZeroColumns` removes
them before fitting, and {func}`~inversion_toolbox.general_utils.data_prep.restoreZeroColumns` maps the estimate
back to the full width, with zeros at the dropped elements:

```python
from inversion_toolbox.general_utils.data_prep import dropZeroColumns, restoreZeroColumns, scaleDataGibbs
from inversion_toolbox.models.gibbs_lin import GibbsSparse

n = M.shape[1]
M_trim, cols_keep = dropZeroColumns(M)          # extra matrices (Mh, Mv, Mt) can be passed too
y_s, M_s = scaleDataGibbs(y, M_trim)

model = GibbsSparse(positivity=True, seed=0).fit(y_s, M_s)
x_hat, sigma_x_hat, omega_hat = model.getFittedValues()
x_hat = restoreZeroColumns(x_hat, cols_keep, n)                # (n,)
sigma_x_hat = restoreZeroColumns(sigma_x_hat, cols_keep, n)    # (n, n)
```
