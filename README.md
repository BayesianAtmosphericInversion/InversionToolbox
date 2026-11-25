# InversionToolbox
Standard methods of atmopsheric inverse modelling

## Installation

Tl;dr for full package: `pip install -e ".[maps,test,notebooks]"` assuming Python >= 3.11.

The toolbox is the Python package `inversion_toolbox` (pip name `inversion-toolbox`).
Requires Python >= 3.11.

From the repository root:

```bash
pip install -e .                 # editable install of the package
pip install -e ".[maps]"         # + cartopy, for the geographic plots (viz_tools.plot_predicted_shifts)
pip install -e ".[test]"         # + pytest, for running the test suite
pip install -e ".[notebooks]"    # + jupyterlab/ipykernel, for the walkthrough notebooks
```

Extras can be combined, e.g. `pip install -e ".[maps,test,notebooks]"`. 

Assuming the dependencies are already downloaded: `pip install --no-build-isolation -e .` - this avoids re-downloading.

After installation the package is imported as e.g.

```python
from inversion_toolbox.models.vb_lin import LSAPC
from inversion_toolbox.general_utils.data_prep import scaleDataVB
```

## Repository layout

```
src/inversion_toolbox/     the installable package
    models/                    vb_lin, gibbs_lin, optimisation, bias_corr (+ shared base classes, model_utils)
    general_utils/             data preparation, synthetic data, FLEXPART loading, visualisation
tests/                     pytest test suite (not installed)
.github/workflows/         continuous integration: runs the test suite on every push and pull request
walkthroughs/              walkthrough notebooks (not installed)
scripts/                   ETEX processing scripts (not installed)
sbi_experiments/           SBI experiments: notebooks + sbi_models/ (not installed, see below)
data/                      ETEX1_hysplit_bilin_data/ (HYSPLIT .mat), ETEX_box/ (FLEXPART, downloaded separately)
results/                   saved model outputs used by the notebooks
blinddeconv_mex/           original MATLAB code (reference for the PAMILT / GCV ports)
```


## Content
Structure of the code (`src/inversion_toolbox/`):
- models -> 3 types of models:
	-    vb_lin -> 3 models Sparse/Ridge/LSAPC
	- gibbs_lin -> 3 models Sparse/Ridge/LSAPC
	- bias_corr -> 3 models ElasticBilinear/ElasticGPBilinear/PAMILTCorrection
	- optimisation -> 1 model PAMILTSource
- general_utils -> contains data preparation/basic synth data generation/vizualization tools/load structured FLEXPART data as SRS matrix


## How to run
All models follow scikit-like structure. Supposing measurements are `y` and SRS-matrix is `M` (`y ~ Mx`).
- Preprocess data, for example scale `y, M = scaleDataVB(y,M)` (optional)
	- We provide tools for whiteing, subtracting background and scaling data in `inversion_toolbox.general_utils.data_prep` 
	- For scaling, we provide a generic `scaleDataVB` or variants specific for Gibbs and PAMILT
- Construct a model `my_model = Sparse()` (or any other model)
	- Optionally with parameters, check docstring for their description
- Fit the model `my_model.fit(y,M)`
	- Bias-corr requires additional SRS-matricies in fit, check docstring for description
	- By-default, models check convergence by rate of change of `x_hat`, `V_hat` and `omega_hat`.
- Get results via fitted values `mu_x, sigma_x, omega_hat = my_model.getFittedValues()`
- Get prediction `yPredict = my_model.predict(M)`
- Run visualisations from `inversion_toolbox.general_utils.viz_tools`

You may also check out our walkthrough notebooks ran on synthetic data or our walkthrough notebooks ran on ETEX dataset. All notebooks are in `walkthroughs/` and are meant to be run with `walkthroughs/` as the working directory (the default in Jupyter and VS Code); data are read from `../data/` and results from `../results/`.

We recommend starting with `01-walkthrough_starter` where are all essentials shown, as well as how to work with Vartiational Bayes (VB) models. At the end of the notebook you will also find how to utilize Gibbs models and pass in `x_0` to them.

Other walkthrough-specific notebooks include `02a-walkthrough_bilinear` (showcasing `ElasticBilinearModel` and `ElasticGPBilinearModel`) and `02b-walkthrough_PAMILT` (showcasing PAMILT with only source term - `PAMILTSource` - and full PAMILT - combination of `PAMILTSource` and `PAMILTCorrection`). We also provide ETEX notebooks: `03-walkthrough_ETEX_linear`, `04a-walkthrough_ETEX_bilinear`, `04b-walkthrough_ETEX_PAMILT` and `05-walkthrough_FLEXPART_ETEX_load`.

Finally, for easier showcase, we also present `ETEX_bilinear_final_runs` where you can see estimates produced by all 3 bilinear models (`ElasticBilinearModel`+LS-APC, `ElasticGPBilinearModel`+LS-APC, PAMILT).

The scripts in `scripts/` (`run_ETEX_BiasCorr.py`, `generate_l_curve_data.py`) resolve their data and results paths from their own location, so they can be run from any working directory, e.g. `python scripts/run_ETEX_BiasCorr.py`.

### How to get ETEX dataset

A preprocessed version of Hysplit run on the ETEX (`.mat`) is containted within this GitHub project `data/ETEX1_hysplit_bilin_data/ETEX1_biasCorr_data.mat`.

The files for FLEXPART run on the ETEX are to be downloaded from following Zenodo dataset: TODO(placeholder): Zenodo link. Place them in `data/ETEX_box/`.


## Running tests

With the package installed (`pip install -e ".[test]"`), from the repository root:

```bash
python -m pytest
```

See `tests/README.md` for what is tested.

The same test suite, including the coding-style and comment-density checks, runs automatically on GitHub Actions
(continuous integration, `.github/workflows/tests.yml`) for every push and pull request, on Python 3.11, 3.12 and 3.13.

# Coding style and principles

The toolbox is written to be read by the scientific community. Where readability of the equations or consistency with the cited articles conflicts with generic Python conventions, the equations and the articles win.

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

# Questions/problems to check

- Documentation
- Placeholders
- Zenodo dataset

## Placeholders to fill before publishing

Every placeholder contains the text `TODO(placeholder)`, so `grep -rn "TODO(placeholder)" .` lists them all.

| Placeholder | Where | What to fill in |
|---|---|---|
| version | `pyproject.toml` -> `[project] version` | release version (currently `0.1.0`, first development version) |
| authors | `pyproject.toml` -> `[project] authors` | author name(s) and e-mail(s) |
| license | `pyproject.toml` -> `[project] license` and `LICENSE` | chosen license: identifier in `pyproject.toml`, full license text in `LICENSE` |
| project URLs | `pyproject.toml` -> `[project.urls]` | repository URL (optionally documentation / paper links) |
| dependency lower bounds | `pyproject.toml` -> `[project] dependencies` | currently the versions of the tested environment; relax them once older versions are tested |
| Zenodo link | `README.md` -> "How to get ETEX dataset" | link to the Zenodo dataset with the FLEXPART ETEX files |
