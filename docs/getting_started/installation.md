# Installation

InversionToolbox requires Python 3.11 or newer. It is installed from a clone of the repository as the
package `inversion_toolbox` (pip name `inversion-toolbox`):

```bash
git clone https://github.com/BayesianAtmosphericInversion/InversionToolbox.git
cd InversionToolbox
pip install -e .
```

This installs the required dependencies: numpy, scipy, matplotlib, pandas, h5py and tqdm.

## Optional extras

| Extra | Adds | Needed for |
|---|---|---|
| `maps` | cartopy | the geographic plots of {func}`~inversion_toolbox.general_utils.viz_tools.plot_predicted_shifts` |
| `test` | pytest, pylint | running the test suite in `tests/` |
| `notebooks` | jupyterlab, ipykernel | running the walkthrough notebooks in `walkthroughs/` |
| `docs` | sphinx, pydata-sphinx-theme, myst-nb | building this documentation |

Extras can be combined, e.g. everything except the documentation tools:

```bash
pip install -e ".[maps,test,notebooks]"
```

If the dependencies are already installed in the environment, `pip install --no-build-isolation -e .` avoids
downloading them again. It uses the environment's own setuptools, which must be version 77 or newer
(`pip install -U "setuptools>=77"`).

## Checking the installation

```bash
python -c "import inversion_toolbox"
python -m pytest            # with the test extra, from the repository root
```

## Docker

A Docker image with the package, all extras, the walkthrough notebooks and the HYSPLIT ETEX data is also
available, see {doc}`../development/docker`.
