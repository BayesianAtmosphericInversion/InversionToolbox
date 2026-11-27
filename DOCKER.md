# Docker

The Docker image contains the package with all extras (Python 3.11, the dependency versions of the tested
environment, listed in `docker/requirements-lock.txt`), the walkthrough notebooks, the scripts, the tests and
the HYSPLIT ETEX data. It does not contain `results/` or the FLEXPART data `data/ETEX_box/`
(from Zenodo, [10.5281/zenodo.24584567](https://doi.org/10.5281/zenodo.24584567)): mount them from the
host as shown below. The image runs as the non-root user `inversion` (UID 1000) in
`/home/inversion/InversionToolbox`, with the same folder layout as this repository.

## Getting the image

Get the image, either the published one or built from the repository root:

```bash
docker pull ghcr.io/bayesianatmosphericinversion/inversiontoolbox:0.1.0
docker build -t inversion-toolbox .
```

## Running the image

Run JupyterLab and open the `http://127.0.0.1:8888/lab?token=...` link printed in the terminal
(the `data/ETEX_box` mount is only needed for `05-walkthrough_FLEXPART_ETEX_load`):

```bash
docker run --rm -p 8888:8888 \
  -v "$PWD/results:/home/inversion/InversionToolbox/results" \
  -v "$PWD/data/ETEX_box:/home/inversion/InversionToolbox/data/ETEX_box" \
  ghcr.io/bayesianatmosphericinversion/inversiontoolbox:0.1.0
```

Run the test suite, a script, or a shell instead:

```bash
docker run --rm ghcr.io/bayesianatmosphericinversion/inversiontoolbox:0.1.0 python -m pytest
docker run --rm -v "$PWD/results:/home/inversion/InversionToolbox/results" \
  ghcr.io/bayesianatmosphericinversion/inversiontoolbox:0.1.0 python scripts/run_ETEX_BiasCorr.py
docker run --rm -it ghcr.io/bayesianatmosphericinversion/inversiontoolbox:0.1.0 bash
```

In Windows PowerShell, write `${PWD}` instead of `$PWD` and end continued lines with a backtick instead of `\`.

Dev note for publishing a new image version: set `version` in `pyproject.toml` and push a tag `vX.Y.Z` with the same
  number.
