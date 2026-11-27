# InversionToolbox

Bayesian (Variational Bayes, Gibbs sampling) and optimisation methods for atmospheric inverse modelling
of source terms, including bias correction of systematic model errors.

All models share one scikit-like interface. Construct a model, fit it to the measurements `y` and the
source-receptor sensitivity (SRS) matrix `M` (`y ~ M x`), then read the estimates and predict:

```python
from inversion_toolbox.models.vb_lin import LSAPC

model = LSAPC(positivity=True).fit(y, M)
x_hat, sigma_x_hat, omega_hat = model.getFittedValues()
y_predict = model.predict(M)
```

- {doc}`getting_started/index`: installation, a first fit and the ETEX data.
- {doc}`user_guide/index`: the model families, data preparation, bias correction and conventions.
- {doc}`examples/index`: the walkthrough notebooks on synthetic and ETEX data.
- {doc}`api/index`: every model and utility function.

```{toctree}
:hidden:
:maxdepth: 2

getting_started/index
user_guide/index
examples/index
api/index
development/index
references
```
