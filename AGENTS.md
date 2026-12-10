# AGENTS.md

Guidance for AI coding agents working with **InversionToolbox**.

- **Part A** is for agents helping a *user* apply the toolbox to their data (most readers).
- **Part B** is for agents helping a *developer* change the toolbox itself.

The human-written documentation is the source of truth; this file points into it and lists what agents most
often get wrong. Paths are relative to the repository root.

---

## What this project is

A Python library (`inversion_toolbox`, pip name `inversion-toolbox`, Python >= 3.11, MIT) for **atmospheric
inverse modelling of source terms**: estimate the source term `x` from measurements `y` and a
source-receptor sensitivity (SRS) matrix `M`, with `y = M x + e`. It provides

- Variational Bayes models (`Ridge`, `Sparse`, `LSAPC`),
- Gibbs sampling models (`GibbsRidge`, `GibbsSparse`, `GibbsLSAPC`),
- an optimisation model (`PAMILTSource`, L1 + total-variation penalty),
- bias-correction wrappers that also correct systematic errors of `M` (`ElasticBilinearModel`,
  `ElasticGPBilinearModel`, `PAMILTCorrection`).

The code is written to be read by scientists: variable names follow the notation of the article each model
implements (cited in its docstring and in `docs/references.md`).

## Where to look

| Question | File |
|---|---|
| Install, extras | `docs/getting_started/installation.md` |
| A first fit, end to end | `docs/getting_started/quickstart.md` |
| Which model, priors, positivity, convergence | `docs/user_guide/models.md` |
| Scaling, background, whitening, zero columns | `docs/user_guide/data_preparation.md` |
| Bias-correction models, worked snippets, model choice | `docs/user_guide/bias_correction.md` |
| Shapes, names, return values of every model family | `docs/user_guide/conventions.md` |
| ETEX / FLEXPART data | `docs/getting_started/data.md` |
| Worked examples with outputs | `walkthroughs/*.ipynb` (start with `01-walkthrough_starter.ipynb`) |
| Every parameter of a class or function | its NumPy-style docstring in `src/inversion_toolbox/` |
| Article behind each model | `docs/references.md` |

Before writing code for a user, read the matching user-guide page and the docstring of the class you use: the
constructor parameters are the article's hyperparameters and their defaults matter.

---

# Part A: using the toolbox

## Setup

```bash
pip install -e .                          # from the repository root; core deps: numpy, scipy, matplotlib, pandas, h5py, tqdm
pip install -e ".[maps,notebooks]"        # + cartopy (geographic plots), jupyterlab (walkthroughs)
python -c "import inversion_toolbox"      # check
```

A Docker image with everything installed is described in `DOCKER.md`.

## Imports

The API is **camelCase** for functions and methods (`scaleDataVB`, `getFittedValues`, `getHistory`); only the
plotting functions in `viz_tools` are snake_case (`plot_bayesian`). Do not guess snake_case names such as
`get_fitted_values` or `scale_data_vb`: they do not exist.

```python
from inversion_toolbox.models.vb_lin import Ridge, Sparse, LSAPC
from inversion_toolbox.models.gibbs_lin import GibbsRidge, GibbsSparse, GibbsLSAPC
from inversion_toolbox.models.optimisation import PAMILTSource
from inversion_toolbox.models.bias_corr import ElasticBilinearModel, ElasticGPBilinearModel, PAMILTCorrection
from inversion_toolbox.models.general_model import ConvergenceWarning
from inversion_toolbox.general_utils.data_prep import scaleDataVB, scaleDataGibbs, scaleDataPAMILT, lambdaGCVPAMILT
from inversion_toolbox.general_utils import viz_tools
```

## Shapes

| Quantity | Shape | Meaning |
|---|---|---|
| `y` | `(p,)` | measurements (1-D numpy array) |
| `M` | `(p, n)` | SRS matrix, one row per measurement, one column per source element |
| `x_hat` | `(n,)` | estimated source term (as returned by `getFittedValues()`) |
| `sigma_x_hat` | `(n, n)` | posterior covariance of `x` (Bayesian models) |
| `Mh`, `Mv`, `Mt` | `(p, n)` | correction matrices of the Elastic bias-correction models |
| `index_L` | `(p, p)` | topology of coupled measurements, 1 strictly below the diagonal, 0 elsewhere |

## The workflow

Every model has the same scikit-like interface: construct, `fit()` (returns the model), read the estimates.

```python
from inversion_toolbox.general_utils.data_prep import scaleDataVB
from inversion_toolbox.models.vb_lin import LSAPC

y_orig, M_orig = y.copy(), M.copy()          # keep the original scale
y, M = scaleDataVB(y, M)                      # scaling matched to the model family (table below)

model = LSAPC(positivity=True).fit(y, M)
x_hat, sigma_x_hat, omega_hat = model.getFittedValues()
history = model.getHistory()                  # per-iteration estimates, dict
y_predict = model.predict(M_orig)             # predict with the ORIGINAL M
print(model.rmse(y_orig, M_orig))
```

Bias-correction models take the correction matrices in `fit()`, `predict()` and `rmse()` as well, e.g.
`model.fit(y, M, Mh, Mv, Mt)` and `model.predict(M_orig, Mh_orig, Mv_orig, Mt_orig)`.

## Loading and saving an SRS matrix from FLEXPART

`loadFlexpartSRS` builds `y` and `M` from a FLEXPART backward run (`grid_time_*.nc`) and a measurement CSV, for
one known source location. Reading the FLEXPART file takes minutes, so load once, save with numpy, and load the
saved file in every later run. Full example: `walkthroughs/05-walkthrough_FLEXPART_ETEX_load.ipynb`; all
parameters (units, height level, species, tolerances): the docstring of `loadFlexpartSRS`.

**1. Load from FLEXPART once and save as `.npz`**

```python
import os

import numpy as np

from inversion_toolbox.general_utils.load_flexpart import loadFlexpartSRS

# ETEX-1 data from Zenodo, placed in data/ETEX_box/ (paths relative to the repository root)
flexpart_output_dir = "data/ETEX_box/ETEXI/OUT"                   # contains exactly one grid_time_*.nc
measurement_csv_path = "data/ETEX_box/ETEXI/data/etex1_data.csv"  # one row per FLEXPART release point

# known source location (ETEX-1 release site), snapped to the nearest grid cell
y, M = loadFlexpartSRS(flexpart_output_dir, measurement_csv_path, source_lon=-2.01, source_lat=48.06)

results_file = "results/ETEX_box_My.npz"
os.makedirs(os.path.dirname(results_file), exist_ok=True)
np.savez(results_file, y=y, M=M)
```

**REMEMBER: the loadFlexpartSRS is SLOW** as such, unless requested otherwise, save the results inside `.npz` for future loading. 

**2. Load the saved `.npz` in later runs**

```python
import numpy as np

data = np.load("results/ETEX_box_My.npz")
y, M = data["y"], data["M"]          # y: (p,), M: (p, n); for ETEX-1: (3104,) and (3104, 129)
```

Then continue with the workflow above (keep `y_orig`, `M_orig`, scale, fit). By default `x` is in ng per time bin
(`output_units="ng"`), and measurements below `min_valid_value` (default 0) are dropped from `y` and `M`. The
FLEXPART run does not contain the true release; the walkthrough builds `x_true` for ETEX-1 by hand.

## Choosing a model

| Situation | Start with |
|---|---|
| Source term is sparse and smooth in time (typical release) | `LSAPC(positivity=True)` |
| Source term is sparse, no smoothness assumed | `Sparse(positivity=True)` |
| Only a norm penalty wanted / baseline | `Ridge` |
| Posterior samples needed, or the VB approximation is in doubt | the `Gibbs*` counterpart (slower; set `seed` for reproducibility) |
| Point estimate with L1 + TV penalty (PAMILT) | `PAMILTSource` |
| `M` is believed to be systematically wrong (shifted plume) | a bias-correction wrapper, see `docs/user_guide/bias_correction.md` ("Choosing a model") |

Source terms are usually non-negative: pass `positivity=True` unless the user says otherwise.

## Scaling: one function per family

| Models | Scale with | Prediction |
|---|---|---|
| Variational Bayes, Elastic bias correction | `scaleDataVB(y, M, *extra)` | `x_hat` is already in original units; `predict(M_orig, ...)` |
| Gibbs sampling | `scaleDataGibbs(y, M, *extra)` | as above |
| `PAMILTSource`, `PAMILTCorrection` | `y_s, M_s, scale_factor = scaleDataPAMILT(y, M)` | pass `scale_factor=` to the model; then `predict(M_orig)` |

Extra matrices with the layout of `M` (`Mh`, `Mv`, `Mt`) are passed to `scaleDataVB` / `scaleDataGibbs` so they
are scaled by the same factor. Subtract the background (`subtractBackgroundMeasurements`) and whiten
(`whiteningMeasurementsObservationErr`) *before* scaling.

## What `getFittedValues()` returns

| Model | Returns |
|---|---|
| VB and Gibbs models | `x_hat, sigma_x_hat, omega_hat` (`omega` = precision of the measurement noise) |
| `PAMILTSource` | `x_hat`, a zero `(n, n)` placeholder, the value of the regularization term |
| `ElasticBilinearModel`, `ElasticGPBilinearModel` | `x_hat, sigma_x_hat, omega_hat, (h_h, h_v, h_t)` |
| `PAMILTCorrection` | `x_hat, h_hat` |
| `TrueReleaseModel` | the fixed `x`, a zero covariance, `omega_hat` (test helper, not an estimator of `x`) |

Calling `getFittedValues()`, `getHistory()`, `predict()` or `rmse()` before `fit()` raises `ValueError`.

## Pitfalls agents hit

1. **Wrong scaling or predicting on scaled data.** Use the scaling function of the model family, keep
   `y_orig`/`M_orig`, and predict with the original `M`. For PAMILT, without `scale_factor` the models warn and
   report `x_hat` in the scaled space.
2. **PAMILTCorrection scale factor.** Pass `scale_factor` to `PAMILTCorrection` only; the inner `PAMILTSource`
   gets `scale_factor=1` and `iter_count=1`. `lambda_reg` from `lambdaGCVPAMILT` is a starting point, not a tuned value.
3. **Inner models of bias-correction wrappers.** Construct them with `flag_check_convergence=False` (and usually
   `show_progress=False`); the wrapper checks convergence of the whole fit. Do not call `fit()` on the inner
   model yourself.
4. **`ElasticGPBilinearModel` with a VB inner model.** `reduced_warmup_IM` defaults to 50 (meant for a Gibbs
   inner model); set `reduced_warmup_IM=None` for a VB inner model. `fit()` also needs `train_coordinates`
   `(p, 4)` and `shvt`. This model is the newest one and is still being developed.
5. **`index_L`.** Must be `(p, p)` with ones strictly below the diagonal; invalid matrices raise, a missing one
   warns (corrections are then independent). Build it from station distances and overlapping time windows,
   as in `scripts/run_ETEX_BiasCorr.py` or `walkthroughs/04a-walkthrough_ETEX_bilinear.ipynb`.
6. **Gibbs attributes.** After `fit()`, the attributes `x_hat`, `omega_hat`, `V_hat` of a Gibbs model hold the
   *last sample*; the posterior mean and covariance come from `getFittedValues()`, the samples from
   `getFittedSamples()`. `warmup` must be smaller than `iter_count`.
7. **All-zero columns of `M`** (source elements no measurement sees) make Gibbs sampling unstable: remove them
   with `dropZeroColumns` and map results back with `restoreZeroColumns`.
8. **`ConvergenceWarning`** means the estimates were still changing over the last `convergence_limit_iter`
   iterations: increase `iter_count` rather than silencing the warning.
9. **MATLAB `.mat` files read with h5py** (e.g. `data/ETEX1_hysplit_bilin_data/ETEX1_biasCorr_data.mat`) come
   out transposed (`M` is stored as `(n, p)`) and their index arrays are 1-based (`ind0 - 1`). Follow the loading
   code in `scripts/run_ETEX_BiasCorr.py` or the ETEX walkthroughs.
10. **Run time.** VB fits on small problems take seconds; Gibbs, PAMILT (`iter_count` in the tens of thousands)
    and bias-correction fits on ETEX can take tens of minutes. Save results (`np.save`, `np.savez`) instead of
    refitting, and tell the user before starting a long run.
11. **Synthetic data.** `general_utils.data_generation_test_only` (`generateData`, `generateBiasedData`) is for
    demonstrations and tests, not for real inversions.
12. **FLEXPART data** are not in the repository: download `ETEX_box` from Zenodo
    ([10.5281/zenodo.24584567](https://doi.org/10.5281/zenodo.24584567)) into `data/ETEX_box/`.
    `loadFlexpartSRS` takes minutes; cache its output (see "Loading and saving an SRS matrix from FLEXPART").
13. **Paths.** Walkthrough notebooks expect `walkthroughs/` as the working directory (`../data`, `../results`);
    scripts in `scripts/` work from any directory.
14. **Geographic maps** (`viz_tools.plot_predicted_shifts`) need the `maps` extra (cartopy).

When a user only wants to *apply* the toolbox, write their code in their own script or notebook; do not edit
files under `src/inversion_toolbox/`.

---

# Part B: changing the toolbox (developers' agents)

## Commands (from the repository root)

```bash
pip install -e ".[test,docs]"
python -m pytest                                              # ~230 tests, about 2 minutes
pylint src/inversion_toolbox scripts tests                    # project config in pyproject.toml
python -m sphinx -W --keep-going -b html docs docs/_build/html  # warnings are errors
```

The test suite contains two style checks that ordinary code changes can break:

- `tests/test_coding_style.py`: Pylint score of `src/inversion_toolbox`, `scripts` and `tests` must be >= 9.0.
- `tests/test_comment_density.py`: (comment + docstring lines) / (all non-blank lines) of
  `src/inversion_toolbox/models`, `src/inversion_toolbox/general_utils` and `scripts` must lie within 30-60%.
  New code needs comments; very long docstrings can push it over the limit.

CI (`.github/workflows/`) runs the tests on Python 3.11-3.15, builds the docs, and builds and tests the Docker
image on every push and pull request.

## Repository map

| Path | What it is | Edit? |
|---|---|---|
| `src/inversion_toolbox/models/` | models: `vb_lin/`, `gibbs_lin/`, `optimisation/`, `bias_corr/`, base classes, `model_utils.py` | yes |
| `src/inversion_toolbox/general_utils/` | data preparation, synthetic data, FLEXPART loading, plotting | yes |
| `tests/` | pytest suite; `tests/README.md` lists what each file covers | yes |
| `docs/` | Sphinx sources; `docs/api/*.rst` lists the API pages by hand | yes |
| `walkthroughs/` | demo notebooks, rendered in the docs with their saved outputs (never executed there) | cell-level edits only |
| `scripts/` | ETEX run scripts; code in `main()`, paths anchored at the repo root via `__file__` | yes |
| `docs/api/generated/`, `docs/examples/notebooks/`, `docs/_build/` | generated at docs build, git-ignored | no |
| `sbi_experiments/` | SBI experiments, not installed, ignored by Pylint, notation intentionally untouched | no |
| `blinddeconv_mex/` | original MATLAB code, reference for the PAMILT / GCV ports | no |
| `docker/requirements-lock.txt` | exact versions of the Docker image | only on purpose |
| `data/`, `results/` | input data and saved outputs used by notebooks | no |

## Architecture rules

- **Class hierarchy.** `ModelUserInterface` -> `BayesianModelUserInterface` -> `LinearBayesianModel` -> VB
  models, `TrueReleaseModel`, `GibbsLinearBayesian` -> Gibbs models; `OptimisationModelUserInterface` ->
  `GeneralOptimisationX` -> `PAMILTSource`; `BilinearModelUserInterface` -> `BayesianBilinear` (Elastic models)
  and `OptimisationBilinear` (`PAMILTCorrection`).
- **Bookkeeping in bases, equations in leaves.** Iteration loops, history, convergence checks and getters live in
  the abstract bases. Each model's update equations (`_update_x`, `_update_V`, `_update_omega`, ...) live in that
  model's own file, so it can be audited against its article.
- **The duplication is intentional.** Do not merge near-identical update equations of sibling models into a shared
  base or helper, and do not merge the `BayesianBilinear` and `OptimisationBilinear` fit loops. Only model-agnostic
  maths (truncated-normal moments, covariance clipping, GCV, TV operators) belongs in `models/model_utils.py`.
- **Wrapper contract.** Bias-correction wrappers call `model_inner.fit(...)` normally in the first outer
  iteration and with `skip_standard_init=True` afterwards (warm start from the current fitted state). Every
  model that can be an inner model must accept `skip_standard_init` in `fit()`.
- **Interface.** `fit()` always returns `self`; results are read with `getFittedValues()` / `getHistory()`.
  Vectors are stored as column vectors `(n, 1)` inside the models and returned flattened. `fit()`/`predict()`
  signatures differ by family on purpose.
- **No `get_params()` / `set_params()`** reflection layer; do not add one.
- **Preserve behaviour.** Refactors must not change numerical output unless that is the stated goal.

## Conventions (full version: `CODE_STYLE.md`)

- Classes `PascalCase` with capitalised acronyms (`LSAPC`, `PAMILTSource`); public functions and methods
  `lowerCamelCase`; private methods (`_update_x`) and `viz_tools` plotting functions `snake_case`; variables
  `snake_case`, where a segment may be the article's symbol (`M`, `MTM`, `M_tilde`, `V_hat`, `index_L`).
- `_hat` = estimate (public, inspected after `fit()`); `_0` = prior/hyperparameter (set in the constructor, never
  changed by `fit()`); leading `_` = internal state or algorithm knob (still a documented constructor parameter).
- Modules, folders, scripts and notebooks `lowercase_snake_case`; `ETEX` stays capitalised.
- NumPy-style docstrings on every module, public class and function, with shapes in the type line
  (`M : np.ndarray, (p, n)`); model class docstrings cite the article's DOI.
- Type hints on signatures; imports grouped stdlib / third-party / `inversion_toolbox`; no wildcard imports.
- Line length is not limited (equations stay on one line). The Pylint config in `pyproject.toml` encodes these
  rules; do not re-enable the checks it disables on purpose.
- Tests: plain pytest functions with a one-line docstring; shared module fixtures as
  `@pytest.fixture(name="fitted")` on `def fixture_fitted(...)`; models built through `tests/model_factories.py`
  (small, quiet, seeded defaults) on data matching their prior (`PRIOR_DATA`).

## Checklists

**New public function or class**
1. NumPy docstring (+ article DOI for a model), type hints, comments in the equations.
2. Re-export it in the subpackage `__init__.py` and its `__all__` (models).
3. Add it to the right `docs/api/*.rst` autosummary list (they are not discovered automatically).
4. For a model: add it to `docs/user_guide/models.md`, `docs/references.md`, a factory and `PRIOR_DATA` entry in
   `tests/model_factories.py`, and make sure the contract and shape tests cover it.
5. Run `python -m pytest` and the docs build.

**Changed behaviour or parameters**: update the docstring, the affected `docs/user_guide/*.md` page, and the
walkthrough that demonstrates it (cell-level edits; do not rewrite whole notebooks).

**Release**: set `version` in `pyproject.toml` and push a tag `vX.Y.Z` with the same number (CI checks they match
and publishes the Docker image).

## File format

All project text files (`.py`, `.md`, `.toml`, `.yml`, `.txt`, `.ipynb`, ...) use **CRLF** line endings; there is
no `.gitattributes` enforcing it. Keep CRLF when creating or rewriting files, and check new files at byte level.

## Open placeholders

Text marked `TODO(placeholder)` is waiting for real values - **do not invent them**.
