# Coding style and principles

The toolbox is written to be read by the scientific community. This coding style was developed to make code consistent with the current literature. Here we describe the coding style utilized to achieve those principles in the code.

## Naming

| What | Style | Examples |
|---|---|---|
| Classes | `PascalCase`, acronyms stay capitalised | `Ridge`, `LSAPC`, `PAMILTSource`, `ElasticGPBilinearModel` |
| Public functions and methods | `lowerCamelCase` | `scaleDataVB`, `loadFlexpartSRS`, `getFittedValues` |
| Private methods (leading `_`) | `snake_case`, mirroring the article equations | `_update_x`, `_update_L_psi`, `_fit_bias_corr` |
| Plotting functions in `viz_tools` | `snake_case` | `plot_bayesian`, `multi_L_curve` |
| Variables, arguments, attributes | `snake_case`, a segment may be a mathematical symbol as written in the article | `M`, `Mh`, `MTM`, `M_tilde`, `index_L`, `V_hat`, `LWLT_hat`, `noise_var` |
| Modules, scripts, notebooks, folders | `lowercase_snake_case`, the acronym `ETEX` stays capitalised | `pamilt_source.py`, `ETEX1_hysplit_bilin_data/` |

Suffixes and prefixes carry meaning:
- `_hat` marks a estimated quantity (`x_hat`, `sigma_x_hat`, `omega_hat`, `V_hat`) similar to a common statistical notation. These are public and meant to be inspected after `fit()`.
- `_0` marks a prior/hyperparameter constant in each model's own article notation (`theta_0`, `rho_0`, `l_0`, `v_0`). They are set once at construction and never updated by `fit()`.
- A leading underscore marks internal state or a pure algorithm-control knob (`_iter_count`, `_step_scale_x`). It keeps IDE autocompletion focused on what a user needs and is not an access restriction: such knobs are still documented constructor parameters.

## Model structure

- Every model follows the same scikit-like interface: `fit()` always returns `self` (so calls can be chained), results are read with `getFittedValues()` / `getHistory()`, and `predict()` returns the predicted measurements.
- The class hierarchy separates bookkeeping from equations. Iteration loops, history tracking and convergence checks live in the abstract base classes. The model-specific update equations (`_update_x`, `_update_V`, `_update_omega`, ...) stay in each model's own file, even when they are nearly identical across sibling models. This is intentional: each model file can be checked against its article without following `super()` calls.
- Only model-agnostic math (truncated normal moments, covariance clipping, GCV, TV operators, ...) is shared, in `models/model_utils.py`.
- Bias-correction models wrap an inner model (`model_inner`) and drive it one outer iteration at a time. The first outer iteration calls `model_inner.fit()` normally, every later one with `skip_standard_init=True`, which warm-starts from the inner model's current fitted state. Every inner model's `fit()` therefore accepts `skip_standard_init`.

## Documentation and code

- Every module, public class and public function has a docstring, NumPy style for functions and classes (`Parameters`, `Returns`, `Raises`). Model docstrings cite the article the model comes from.
- Function signatures in `.py` files use type hints.
- Imports are grouped as standard library, third-party, then `inversion_toolbox`, and use explicit names (no `from x import *`).
- Scripts in `scripts/` keep their code in a `main()` function, called under `if __name__ == "__main__":`.
- Tests are plain pytest functions with a one-line docstring. Fixtures shared within a module are declared as `@pytest.fixture(name="fitted")` on a function named `fixture_fitted`.

## Linting

The Pylint configuration in `pyproject.toml` (`[tool.pylint.*]`) encodes the rules above. From the repository root:

```bash
pylint src/inversion_toolbox scripts tests
```

It deliberately does not report:
- line length, because readability of the equations is more important,
- duplicate code, because the update equations are repeated across sibling models on purpose,
- too many arguments/locals/instance attributes, because models are configured through their article hyperparameters and hold all fitted moments,
- access to underscore members, because the bias-correction wrappers drive their inner model and tests inspect internal state,
- differing `fit()`/`predict()` signatures, because they differ by model family on purpose.
