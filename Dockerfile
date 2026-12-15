# Docker image of InversionToolbox: the inversion_toolbox package with all extras (maps, test,
# notebooks), the walkthrough notebooks, the ETEX scripts, the test suite and the HYSPLIT ETEX data.
# Default command: JupyterLab on port 8888. Usage: see the DOCKER.md.
#
# Build:  docker build -t inversion-toolbox .

# Python 3.11 (the tested version) on Debian trixie, pinned by digest so that rebuilds use the same base
FROM python:3.11.18-slim-trixie@sha256:61e01f72680f86a5279ad510818ab7b2ee9f049822589d4e34e33e044360356c

ARG VERSION=0.2.0
LABEL org.opencontainers.image.title="InversionToolbox" \
      org.opencontainers.image.description="Bayesian (Variational Bayes, Gibbs sampling) and optimisation methods for atmospheric inverse modelling of source terms, including bias correction" \
      org.opencontainers.image.source="https://github.com/BayesianAtmosphericInversion/InversionToolbox" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${VERSION}"

# OPENBLAS/OMP_NUM_THREADS=1: repeatable results independent of the host's core count
# (override per run, e.g. docker run -e OPENBLAS_NUM_THREADS=4 ...)
# CARTOPY_DATA_DIR: Natural Earth map data stored in the image, so maps work offline
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    CARTOPY_DATA_DIR=/opt/cartopy_data

# Non-root user; UID/GID 1000 matches the usual first user on Linux hosts, so files written to
# mounted folders (results/) belong to that user
RUN groupadd --gid 1000 inversion \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash inversion

WORKDIR /home/inversion/InversionToolbox

# 1) Exact versions of all dependencies (own layer: reused while only the code changes)
COPY docker/requirements-lock.txt docker/requirements-lock.txt
RUN python -m pip install -r docker/requirements-lock.txt

# 2) Natural Earth layers used by viz_tools.plot_predicted_shifts (coastline, land, ocean, borders).
#    retries 5 times due to possible network-connection issues.
RUN for attempt in 1 2 3 4 5; do \
        python -c "import cartopy; from cartopy.io import shapereader; cartopy.config['data_dir'] = '/opt/cartopy_data'; [shapereader.natural_earth(resolution=r, category=c, name=n) for r in ('110m', '50m', '10m') for c, n in (('physical', 'coastline'), ('physical', 'land'), ('physical', 'ocean'), ('cultural', 'admin_0_boundary_lines_land'))]" && exit 0; \
        echo "Natural Earth download failed (attempt ${attempt}/5), retrying in 30 s"; \
        sleep 30; \
    done; \
    exit 1

# 3) The package itself (regular install; the dependencies above are already in place)
COPY --chown=inversion:inversion pyproject.toml README.md LICENSE ./
COPY --chown=inversion:inversion src/ src/
RUN python -m pip install --no-build-isolation --no-deps . \
    && rm -rf build src/*.egg-info

# 4) Notebooks, scripts, tests and the HYSPLIT ETEX data (same layout as the repository, so the
#    notebooks' ../data and ../results paths work); results/ and data/ETEX_box/ are empty mount points
COPY --chown=inversion:inversion walkthroughs/ walkthroughs/
COPY --chown=inversion:inversion scripts/ scripts/
COPY --chown=inversion:inversion tests/ tests/
COPY --chown=inversion:inversion data/ETEX1_hysplit_bilin_data/ data/ETEX1_hysplit_bilin_data/
RUN mkdir -p results data/ETEX_box \
    && chown inversion:inversion . data results data/ETEX_box docker

USER inversion

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser"]
