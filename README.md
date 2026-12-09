# InversionToolbox
Standard methods of atmospheric inverse modelling.

The README.md contains information regarding installation, content of repository, and how to run (including how to get the data).

## Documentation

The full documentation (installation, user guide, rendered walkthrough notebooks and API reference) is at TODO(placeholder): Read the Docs URL.

To build it locally, from the repository root (needs the `docs` extra, see below):

```bash
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

and open `docs/_build/html/index.html`.

For a quick cheat-sheat of what model does what, please look at documentation: User guide -> Models.

## Installation

TL;DR for full package: `pip install -e ".[maps,test,notebooks,docs]"` assuming Python >= 3.11.

The toolbox is the Python package `inversion_toolbox` (pip name `inversion-toolbox`).
Requires Python >= 3.11.

From the repository root:

```bash
pip install -e .                 # editable install of the package
pip install -e ".[maps]"         # + cartopy, for the geographic plots (viz_tools.plot_predicted_shifts)
pip install -e ".[test]"         # + pytest, for running the test suite
pip install -e ".[notebooks]"    # + jupyterlab/ipykernel, for the walkthrough notebooks
pip install -e ".[docs]"         # + sphinx/pydata-sphinx-theme/myst-nb, for building the documentation
```

Extras can be combined, e.g. `pip install -e ".[maps,test,notebooks,docs]"`. Note: `-e` is optional, without it changes to the source code will not change the toolbox.

Assuming the dependencies are already downloaded: `pip install --no-build-isolation -e .` - this avoids re-downloading. It uses the environment's own setuptools, which must be version 77 or newer (`pip install -U "setuptools>=77"`).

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
docs/                      Sphinx documentation (user guide, API reference; the walkthroughs are copied in at build time)
.readthedocs.yaml          Read the Docs build configuration
.github/workflows/         continuous integration: test suite (tests.yml), documentation build (docs.yml) and Docker image (docker.yml), every push and pull request
Dockerfile, .dockerignore  Docker image definition (see "Docker" below)
docker/                    requirements-lock.txt: exact package versions used in the Docker image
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
- general_utils -> contains data preparation/basic synth data generation/visualization tools/load structured FLEXPART data as SRS matrix


## How to run
All models follow scikit-like structure. Supposing measurements are `y` and SRS-matrix is `M` (`y ~ Mx`).
- Preprocess data, for example scale `y, M = scaleDataVB(y,M)` (optional)
	- We provide tools for whitening, subtracting background and scaling data in `inversion_toolbox.general_utils.data_prep` 
	- For scaling, we provide a generic `scaleDataVB` or variants specific for Gibbs and PAMILT
- Construct a model `my_model = Sparse()` (or any other model)
	- Optionally with parameters, check docstring for their description
- Fit the model `my_model.fit(y,M)`
	- Bias-corr requires additional SRS-matrices in fit, check docstring for description
	- By-default, models check convergence by rate of change of `x_hat`, `V_hat` and `omega_hat`.
- Get results via fitted values `mu_x, sigma_x, omega_hat = my_model.getFittedValues()`
- Get prediction `yPredict = my_model.predict(M)`
- Run visualisations from `inversion_toolbox.general_utils.viz_tools`

You may also check out our walkthrough notebooks ran on synthetic data or our walkthrough notebooks ran on ETEX dataset. All notebooks are in `walkthroughs/` and are meant to be run with `walkthroughs/` as the working directory (the default in Jupyter and VS Code); data are read from `../data/` and results from `../results/`.

We recommend starting with `01-walkthrough_starter` where all essentials are shown, as well as how to work with Variational Bayes (VB) models. At the end of the notebook you will also find how to utilize Gibbs models and pass in `x_0` to them.

Other walkthrough-specific notebooks include `02a-walkthrough_bilinear` (showcasing `ElasticBilinearModel` and `ElasticGPBilinearModel`) and `02b-walkthrough_PAMILT` (showcasing PAMILT with only source term - `PAMILTSource` - and full PAMILT - combination of `PAMILTSource` and `PAMILTCorrection`). We also provide ETEX notebooks: `03-walkthrough_ETEX_linear`, `04a-walkthrough_ETEX_bilinear`, `04b-walkthrough_ETEX_PAMILT` and `05-walkthrough_FLEXPART_ETEX_load`.

Finally, for easier showcase, we also present `ETEX_bilinear_final_runs` where you can see estimates produced by all 3 bilinear models (`ElasticBilinearModel`+LS-APC, `ElasticGPBilinearModel`+LS-APC, PAMILT).

The scripts in `scripts/` (`run_ETEX_BiasCorr.py`, `generate_l_curve_data.py`) resolve their data and results paths from their own location, so they can be run from any working directory, e.g. `python scripts/run_ETEX_BiasCorr.py`.

### How to get ETEX dataset

A preprocessed version of Hysplit run on the ETEX (`.mat`) is contained within this GitHub project `data/ETEX1_hysplit_bilin_data/ETEX1_biasCorr_data.mat`.

The files for FLEXPART run on the ETEX are to be downloaded from following Zenodo dataset: [10.5281/zenodo.24584567](https://doi.org/10.5281/zenodo.24584567). Place them in `data/ETEX_box/`.


## Running tests

With the package installed (`pip install -e ".[test]"`), from the repository root:

```bash
python -m pytest
```

See `tests/README.md` for what is tested.

The same test suite, including the coding-style and comment-density checks, runs automatically on GitHub Actions
(continuous integration, `.github/workflows/tests.yml`) for every push and pull request, on Python 3.11 to 3.15.

# Questions/problems to check

- Documentation: connect the repository on Read the Docs and fill in its URL
- Placeholders

## Placeholders to fill before publishing

Every placeholder contains the text `TODO(placeholder)`, so `grep -rn "TODO(placeholder)" .` lists them all.

| Placeholder | Where | What to fill in |
|---|---|---|
| Read the Docs URL | `README.md` -> "Documentation" | URL of the published documentation |
| How to cite | `docs/references.md` -> "How to cite this toolbox" | citation of the toolbox (and later the CITATION.cff) |

# Missing features

Based on discussion at NILU, following things are pending implementation for future release version:
- Built-in load function for multi-measurements (such as concentrations + depositions within a single vector)
- Built-in load function for multi-heights
- Allowing LS-APC to be "broken into multiple parts" (useful for multi-height releases or multi-source to not correlate uncorrelated things - fe. last measurement from first height level and first of the second height level)
