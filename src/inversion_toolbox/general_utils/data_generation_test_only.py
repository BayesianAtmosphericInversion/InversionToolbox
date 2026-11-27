"""
Simple synthetic data generation (clean and biased) used to test the functionality of the models.
"""

# imports
import numpy as np

def generateGroundTruth(rng: np.random.Generator, shape_M: tuple[int, int], positive: bool) -> tuple[np.ndarray, np.random.Generator]:
    """
    Generate a synthetic ground-truth source vector x_true.

    Draws x_true from a multivariate normal centered at 10 for every source,
    with covariance inv(V) where V = 1e-1 * I.

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator, threaded through and returned for reproducibility.
    shape_M : tuple of (int, int)
        Shape (p,n) of the SRS matrix M; n is used as the length of x_true.
    positive : bool
        Whether or not to clip negative elements of x_true to 0.

    Returns
    -------
    x_true : np.ndarray, (n,)
        Generated ground-truth source vector.
    rng : np.random.Generator
        Same generator instance, returned for chaining into further generate* calls.
    """

    V = np.eye(shape_M[1]) * 1e-1
    x_true = rng.multivariate_normal([10 for _ in range(shape_M[1])], np.linalg.inv(V))
    if positive:
        x_true[x_true < 0] = 0
    return x_true, rng


def generateSRS(rng: np.random.Generator, shape_M: tuple[int, int]) -> tuple[np.ndarray, np.random.Generator]:
    """
    Generate a synthetic SRS matrix M with elements drawn uniformly from [0, 10).

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator, threaded through and returned for reproducibility.
    shape_M : tuple of (int, int)
        Shape (p,n) of the SRS matrix M.

    Returns
    -------
    M : np.ndarray, (p,n)
        Generated SRS matrix.
    rng : np.random.Generator
        Same generator instance, returned for chaining into further generate* calls.
    """

    M = 10 * rng.random(shape_M)

    return M, rng


def generateMeasurements(rng: np.random.Generator, x_true: np.ndarray, M: np.ndarray, noise_var: float) -> tuple[np.ndarray, np.random.Generator]:
    """
    Generate synthetic measurements y = Mx (+ Gaussian noise).

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator, threaded through and returned for reproducibility.
    x_true : np.ndarray, (n,)
        Ground-truth source vector.
    M : np.ndarray, (p,n)
        SRS matrix.
    noise_var : float
        Variance of the additive Gaussian measurement noise.
        If 0, y is returned noiseless.

    Returns
    -------
    y : np.ndarray, (p,)
        Generated measurements.
    rng : np.random.Generator
        Same generator instance, returned for chaining into further generate* calls.
    """

    yTrue = M @ x_true

    if noise_var == 0:
        return yTrue, rng

    output_y = (yTrue + rng.normal(loc=0, scale=np.sqrt(noise_var), size=yTrue.shape[0]).reshape(-1))
    return output_y, rng


def generateData(shape_M: tuple[int, int] = (200,36), seed: int = 5641891, noise_var: float = 0,
                 positive: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a full synthetic dataset (y, M, x_true).

    Convenience wrapper around generateGroundTruth, generateSRS and generateMeasurements
    using a single seed.

    Parameters
    ----------
    shape_M : tuple of (int, int), optional
        Shape (p,n) of the SRS matrix M.
        The default is (200,36).
    seed : int, optional
        Seed for the RNG.
        The default is 5641891.
    noise_var : float, optional
        Variance of the additive Gaussian measurement noise. If 0, y is noiseless.
        The default is 0.
    positive : bool, optional
        Whether or not to clip negative elements of x_true to 0.
        The default is True.

    Returns
    -------
    y : np.ndarray, (p,)
        Generated measurements.
    M : np.ndarray, (p,n)
        Generated SRS matrix.
    x_true : np.ndarray, (n,)
        Generated ground-truth source vector.
    """

    # init RNG with given seed
    rng = np.random.default_rng(seed=seed)

    # generate x_true
    x_true, rng = generateGroundTruth(rng, shape_M, positive)

    # generate M
    M, rng = generateSRS(rng, shape_M)

    # generate y
    y, rng = generateMeasurements(rng, x_true, M, noise_var)

    # return
    return y, M, x_true


def generateBiasedSRS(rng: np.random.Generator, shape_M: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.random.Generator]:
    """
    Generate a synthetic SRS matrix M together with 3 auxiliary matrices (M1, M2, M3)
    used to construct a biased SRS matrix (M + H1@M1 + H2@M2 + H3@M3).

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator, threaded through and returned for reproducibility.
    shape_M : tuple of (int, int)
        Shape (p,n) of the SRS matrices.

    Returns
    -------
    M : np.ndarray, (p,n)
        Generated (unbiased) SRS matrix.
    M1 : np.ndarray, (p,n)
        Generated auxiliary matrix for the first bias axis.
    M2 : np.ndarray, (p,n)
        Generated auxiliary matrix for the second bias axis.
    M3 : np.ndarray, (p,n)
        Generated auxiliary matrix for the third bias axis.
    rng : np.random.Generator
        Same generator instance, returned for chaining into further generate* calls.
    """

    M = 10 * rng.random(shape_M)
    M1 = 10 * rng.random(shape_M)
    M2 = 10 * rng.random(shape_M)
    M3 = 10 * rng.random(shape_M)

    return M, M1, M2, M3, rng


def generateBiasedData(H1: np.ndarray, H2: np.ndarray, H3: np.ndarray, shape_M: tuple[int, int] = (200,36),
                      seed: int = 5641891, noise_var: float = 0,
                      positive: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a full synthetic biased dataset (y, M, M1, M2, M3, x_true).

    Convenience wrapper around generateGroundTruth, generateBiasedSRS and generateMeasurements;
    measurements are generated from the biased SRS matrix M + H1@M1 + H2@M2 + H3@M3.

    Parameters
    ----------
    H1 : np.ndarray, (p,p)
        Bias correction matrix for the first axis (e.g. horizontal). Assumed diagonal.
    H2 : np.ndarray, (p,p)
        Bias correction matrix for the second axis (e.g. vertical). Should be
        diagonal - see H1.
    H3 : np.ndarray, (p,p)
        Bias correction matrix for the third axis (e.g. temporal). Should be
        diagonal - see H1.
    shape_M : tuple of (int, int), optional
        Shape (p,n) of the SRS matrices.
        The default is (200,36).
    seed : int, optional
        Seed for the RNG.
        The default is 5641891.
    noise_var : float, optional
        Variance of the additive Gaussian measurement noise. If 0, y is noiseless.
        The default is 0.
    positive : bool, optional
        Whether or not to clip negative elements of x_true to 0.
        The default is True.

    Returns
    -------
    y : np.ndarray, (p,)
        Generated (biased) measurements.
    M : np.ndarray, (p,n)
        Generated SRS matrix.
    M1 : np.ndarray, (p,n)
        Generated auxiliary matrix for the first bias axis.
    M2 : np.ndarray, (p,n)
        Generated auxiliary matrix for the second bias axis.
    M3 : np.ndarray, (p,n)
        Generated auxiliary matrix for the third bias axis.
    x_true : np.ndarray, (n,)
        Generated ground-truth source vector.
    """

    # init RNG with given seed
    rng = np.random.default_rng(seed=seed)

    # generate x_true
    x_true, rng = generateGroundTruth(rng, shape_M, positive)

    # generate M
    M, M1, M2, M3, rng = generateBiasedSRS(rng, shape_M)

    # generate y
    y, rng = generateMeasurements(rng, x_true, M+H1@M1+H2@M2+H3@M3, noise_var)

    # return
    return y, M, M1, M2, M3, x_true
