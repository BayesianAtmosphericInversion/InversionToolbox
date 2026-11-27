# Conventions

## Shapes

| Quantity | Shape | Meaning |
|---|---|---|
| `y` | `(p,)` | measurements |
| `M` | `(p, n)` | source-receptor sensitivity (SRS) matrix |
| `x` | `(n,)` | source term, one element per source time step or grid cell |
| `Mh`, `Mv`, `Mt` | `(p, n)` | correction matrices of the Elastic bias-correction models |

Inside the models, vectors are stored as column vectors (e.g. `x_hat` is `(n, 1)`); `getFittedValues()`,
`getHistory()` and `predict()` return them flattened.

## Names

The names follow the notation of the articles:

- a `_hat` suffix marks an estimate (`x_hat`, `sigma_x_hat`, `omega_hat`, `V_hat`, `h_hat`); estimates are attributes
  of the fitted model, listed in the *Attributes* (shown as *Variables*) of each model's reference page,
- a `_0` suffix marks a prior value or hyperparameter, set in the constructor and never changed by `fit()`
  (`theta_0`, `rho_0`, `l_0`, `v_0`),
- `omega` is the precision (inverse variance) of the measurement noise.

Classes are `PascalCase` with capitalised acronyms (`LSAPC`, `PAMILTSource`), public functions and methods
`lowerCamelCase` (`scaleDataVB`, `getFittedValues`), and the plotting functions of `viz_tools` `snake_case`
(`plot_bayesian`). See {doc}`../development/coding_style` for the full coding style.

## The model interface

Every model has the same methods:

- `fit(y, M, ...)` fits the model and returns the model itself, so calls can be chained:
  `x_hat, sigma_x_hat, omega_hat = LSAPC().fit(y, M).getFittedValues()`;
- `getFittedValues()` returns the main estimates as a tuple, depending on the model family (table below);
- `getHistory()` returns a dictionary with the estimates per iteration; the model must be constructed with
  `generate_history=True` (the default);
- `predict(M, ...)` returns the predicted measurements, and `rmse(y, M, ...)` the root-mean-square error of the
  prediction.

Calling `getFittedValues()`, `getHistory()`, `predict()` or `rmse()` before `fit()` raises a `ValueError`.

| Models | `getFittedValues()` returns | `getHistory()` keys |
|---|---|---|
| Variational Bayes, Gibbs sampling | `x_hat`, `sigma_x_hat`, `omega_hat` | `x_hat`, `omega_hat` |
| TrueReleaseModel | the fixed `x`, a zero `(n, n)` covariance, `omega_hat` | none (history is not tracked) |
| PAMILTSource | `x_hat`, a zero `(n, n)` placeholder (no covariance), value of the regularization term | `x_hat` |
| ElasticBilinearModel | `x_hat`, `sigma_x_hat`, `omega_hat`, `bias_corr` (tuple of 3 `(p,)` corrections) | `x_hat`, `omega_hat` |
| ElasticGPBilinearModel | as ElasticBilinearModel | `x_hat`, `omega_hat`, `max_normalized_h`, `MSE` |
| PAMILTCorrection | `x_hat`, `h_hat` | `x_hat`, `h_hat` |

The bias-correction models take the correction matrices in `predict()` and `rmse()` too, e.g.
`model.predict(M, Mh, Mv, Mt)` for the Elastic models.

## Gibbs sampling estimates

For the Gibbs models, `getFittedValues()` returns the posterior mean and covariance computed from the samples kept
after `warmup`, while the attributes `x_hat`, `omega_hat`, `V_hat`, ... hold the last sample of the chain. The kept
samples are returned by `getFittedSamples()`.

## Units

`scaleDataVB` and `scaleDataGibbs` scale `y` and `M` by the same factor, so `x_hat` is in the original units. For
PAMILT, pass the factor from `scaleDataPAMILT` as `scale_factor`: the estimates are then reported in the original
units, and `predict()` expects the original, unscaled `M`. See {doc}`data_preparation`.
