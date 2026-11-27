# Quickstart

The toolbox estimates a source term `x` from measurements `y` and a source-receptor sensitivity (SRS) matrix `M`,
assuming `y = M x + e`: `y` has one entry per measurement (`p`), `x` one entry per source element (`n`), and `M` is
`(p, n)`. Every model follows the same steps: prepare the data, construct the model, fit it, read the estimates.

## A first fit

The example below uses a synthetic problem and the LS-APC model, a Variational Bayes model with a prior that favours
sparse and smooth source terms.

```python
import matplotlib.pyplot as plt

from inversion_toolbox.general_utils.data_generation_test_only import generateData
from inversion_toolbox.general_utils.data_prep import scaleDataVB
from inversion_toolbox.general_utils import viz_tools
from inversion_toolbox.models.vb_lin import LSAPC

# synthetic problem: 200 measurements, 36 source elements
y, M, x_true = generateData(noise_var=500)

# keep the original scale, fit on scaled data
y_orig, M_orig = y.copy(), M.copy()
y, M = scaleDataVB(y, M)

# construct and fit the model (fit() returns the model itself)
model = LSAPC(positivity=True).fit(y, M)

# estimates and prediction
x_hat, sigma_x_hat, omega_hat = model.getFittedValues()
y_predict = model.predict(M_orig)
print("RMSE:", model.rmse(y_orig, M_orig))

# overview plot: estimate of x, development of omega, data fit, V_hat
viz_tools.plot_bayesian(x_hat, sigma_x_hat, omega_hat, model.getHistory()["omega_hat"],
                        model.V_hat, y_observed=y_orig, y_predict=y_predict, x_true=x_true)
plt.show()
```

The steps in more detail:

1. **Prepare the data.** {func}`~inversion_toolbox.general_utils.data_prep.scaleDataVB` divides `y` and `M` by the
   same factor, so `x` keeps its scale and predictions can be made with the original `M_orig`. Background
   subtraction, whitening and the scaling functions for the other model families are described in
   {doc}`../user_guide/data_preparation`.
2. **Construct the model.** The constructor takes the prior hyperparameters (suffix `_0`) and the settings of the fit,
   e.g. `iter_count` or `positivity`; see the {class}`~inversion_toolbox.models.vb_lin.LSAPC` reference.
3. **Fit.** `fit(y, M)` runs the iterations and, by default, warns with a `ConvergenceWarning` if the estimates did not
   settle within the last `convergence_limit_iter` iterations.
4. **Read the estimates.** For the Bayesian models, `getFittedValues()` returns the posterior mean of `x`, its
   covariance and the precision of the measurement noise (`omega_hat`). The other fitted quantities, e.g. `V_hat`, are
   attributes of the model, listed in its reference page. `getHistory()` returns their values per iteration.
5. **Predict and visualise.** `predict(M)` returns `M x_hat`; the plotting functions are in
   {doc}`viz_tools <../api/utilities>`.

## Next steps

- {doc}`../user_guide/models` gives an overview of all models: Variational Bayes, Gibbs sampling (e.g.
  {class}`~inversion_toolbox.models.gibbs_lin.GibbsLSAPC`, used with
  {func}`~inversion_toolbox.general_utils.data_prep.scaleDataGibbs`), the PAMILT optimisation model and the
  bias-correction models.
- The {doc}`first walkthrough <../examples/notebooks/01-walkthrough_starter>` shows these steps for all Variational
  Bayes and Gibbs models, and the {doc}`../examples/index` apply the models to the ETEX experiment.
