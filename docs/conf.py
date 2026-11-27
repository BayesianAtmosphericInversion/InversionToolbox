"""
Sphinx configuration of the InversionToolbox documentation.

Build from the repository root (with the package installed: pip install -e ".[docs]"):
    python -m sphinx -W --keep-going -b html docs docs/_build/html
"""

import shutil
import tomllib
from importlib.metadata import version as package_version
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent

with open(REPO_ROOT / "pyproject.toml", "rb") as pyproject_file:
    PYPROJECT = tomllib.load(pyproject_file)["project"]


# --- Project information ------------------------------------------------------------------

project = "InversionToolbox"
author = ", ".join(person["name"] for person in PYPROJECT["authors"])
copyright = "2026, InversionToolbox contributors"  # pylint: disable=redefined-builtin
release = package_version("inversion-toolbox")
version = ".".join(release.split(".")[:2])


# --- Walkthrough notebooks ----------------------------------------------------------------
# The notebooks live in walkthroughs/ (outside the Sphinx source directory). They are copied
# into docs/examples/notebooks/ (git-ignored) at every build; the originals are never modified.

NOTEBOOK_SOURCE_DIR = REPO_ROOT / "walkthroughs"
NOTEBOOK_DOCS_DIR = DOCS_DIR / "examples" / "notebooks"

shutil.rmtree(NOTEBOOK_DOCS_DIR, ignore_errors=True)
NOTEBOOK_DOCS_DIR.mkdir(parents=True)
for notebook in sorted(NOTEBOOK_SOURCE_DIR.glob("*.ipynb")):
    shutil.copy2(notebook, NOTEBOOK_DOCS_DIR / notebook.name)


# --- General configuration ----------------------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "myst_nb",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "jupyter_execute", "**.ipynb_checkpoints"]


# --- API reference (autodoc, autosummary, napoleon) ---------------------------------------

autosummary_generate = True
# Parameters are documented in __init__, Attributes in the class docstring: show both
autoclass_content = "both"
# The docstrings already state the types; keeps the long model signatures readable
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autodoc_default_options = {
    "members": True,
    "inherited-members": True,
    "show-inheritance": True,
}

napoleon_google_docstring = False
napoleon_numpy_docstring = True
# Attributes as a field list: handles grouped names such as "hh_hat, hv_hat, ht_hat : ..."
napoleon_use_ivar = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}


# --- Markdown pages and notebooks (myst-nb) -----------------------------------------------

# The notebooks are rendered with their saved outputs, never executed: the data are not all
# in the repository and some fits take tens of minutes
nb_execution_mode = "off"
myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3


# --- HTML output --------------------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = f"InversionToolbox {release}"
html_theme_options = {
    "github_url": PYPROJECT["urls"]["Repository"],
    "navigation_with_keys": False,
    "show_toc_level": 2,
}
