"""
Shared fixtures for the InversionToolbox test suite.

Run from the repository root, with the package installed (pip install -e ".[test]"):
    python -m pytest

All synthetic measurements carry a small amount of Gaussian noise (1% of the signal's
RMS by default): the models are built for noisy data, and on exactly noiseless data the
noise precision omega_hat has no finite optimum.

Each model family is tested on a source x_true that matches its prior:
    - Ridge (scalar precision v*I)        -> low_norm_data      (small, zero-mean entries)
    - Sparse (ARD, diagonal V)            -> sparse_data        (a few isolated spikes)
    - LS-APC / PAMILT (smooth + sparse)   -> smooth_sparse_data (one smooth release, zeros elsewhere)
The mapping lives in model_factories.PRIOR_DATA.
"""

import numpy as np
import pytest

# The library is imported from the installed package (inversion_toolbox). tests/ itself is
# put on sys.path by pytest (pythonpath = ["tests"] in pyproject.toml), so test modules in
# sub-directories can import conftest and the shared factories from model_factories.py.
from inversion_toolbox.general_utils import data_generation_test_only as data_gen


SEED = 5641891
RELATIVE_NOISE = 0.01


def noisy_problem(x_true, p, seed=SEED, relative_noise=RELATIVE_NOISE):
    """
    Synthetic problem y = M x_true + noise, with M from data_gen.generateSRS and
    noise standard deviation relative_noise * RMS(M x_true).

    Returns
    -------
    y : np.array, (p,)
    M : np.array, (p,n)
    x_true : np.array, (n,)
    """

    x_true = np.asarray(x_true, dtype=float)
    rng = np.random.default_rng(seed)
    M, rng = data_gen.generateSRS(rng, (p, x_true.shape[0]))
    noise_sd = relative_noise * np.sqrt(np.mean((M @ x_true) ** 2))
    y, _ = data_gen.generateMeasurements(rng, x_true, M, noise_sd ** 2)
    return y, M, x_true


# --- sources matching each prior ------------------------------------------------------

def low_norm_source():
    """Small zero-mean entries of both signs (Ridge prior: x ~ N(0, v^-1 I))."""
    return np.random.default_rng(10).normal(scale=3.0, size=8)


def sparse_source():
    """Three isolated spikes in 12 elements (Sparse/ARD prior)."""
    x = np.zeros(12)
    x[[2, 7, 9]] = [15.0, 8.0, 20.0]
    return x


def smooth_sparse_source():
    """One smooth release (Gaussian bump) in 30 time steps, zeros elsewhere (LS-APC/PAMILT prior)."""
    t = np.arange(30)
    return np.where((t >= 10) & (t <= 18), 12.0 * np.exp(-0.5 * ((t - 14) / 2.0) ** 2), 0.0)


@pytest.fixture
def low_norm_data():
    """Noisy problem with a low-norm source (matches the Ridge prior)."""
    return noisy_problem(low_norm_source(), p=60)


@pytest.fixture
def sparse_data():
    """Noisy problem with a sparse source (matches the Sparse prior)."""
    return noisy_problem(sparse_source(), p=60)


@pytest.fixture
def smooth_sparse_data():
    """Noisy problem with a smooth, sparse source (matches the LS-APC prior)."""
    return noisy_problem(smooth_sparse_source(), p=80)


@pytest.fixture
def dense_data():
    """
    Generic problem from data_gen.generateData (dense x_true around 10), with small noise.
    Used where the prior does not matter (data preparation, shape/structure checks).
    """
    y_clean, M, x_true = data_gen.generateData(shape_M=(60, 6), seed=SEED)
    noise_sd = RELATIVE_NOISE * np.sqrt(np.mean(y_clean ** 2))
    noise = np.random.default_rng(SEED).normal(scale=noise_sd, size=y_clean.shape[0])
    return y_clean + noise, M, x_true


@pytest.fixture
def biased_data():
    """Biased problem y = (M + H1 Mh + H2 Mv + H3 Mt) x_true + small noise, M is (40, 6)."""
    p = 40
    rng = np.random.default_rng(SEED)
    H1, H2, H3 = (np.diag(0.1 * rng.random(p)) for _ in range(3))
    # first pass (noiseless) only to size the noise; the same seed gives the same M and x_true
    y_clean = data_gen.generateBiasedData(H1, H2, H3, shape_M=(p, 6), seed=SEED)[0]
    noise_var = (RELATIVE_NOISE * np.sqrt(np.mean(y_clean ** 2))) ** 2
    return data_gen.generateBiasedData(H1, H2, H3, shape_M=(p, 6), seed=SEED, noise_var=noise_var)
