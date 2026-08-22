# imports
import numpy as np

# This file provides simple synthetic data generation functions used to provide a test of funtionality

def generateGroundTruth(rng: np.random.Generator, shapeM: tuple[int, int], positive: bool) -> tuple[np.ndarray, np.random.Generator]:
    """
    Generate a synthetic ground-truth source vector xTrue.

    Draws xTrue from a multivariate normal centered at 10 for every source,
    with covariance inv(V) where V = 1e-1 * I.

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator, threaded through and returned for reproducibility.
    shapeM : tuple(int, int)
        Shape (p,n) of the SRS matrix M; n is used as the length of xTrue.
    positive : bool
        Whether or not to clip negative elements of xTrue to 0.

    Returns
    -------
    xTrue : np.array, (n,)
        Generated ground-truth source vector.
    rng : np.random.Generator
        Same generator instance, returned for chaining into further generate* calls.
    """

    V = np.eye(shapeM[1]) * 1e-1
    xTrue = rng.multivariate_normal([10 for _ in range(shapeM[1])], np.linalg.inv(V))
    if positive:
        xTrue[xTrue < 0] = 0 
    return xTrue, rng


def generateSRS(rng: np.random.Generator, shapeM: tuple[int, int]) -> tuple[np.ndarray, np.random.Generator]:
    """
    Generate a synthetic SRS matrix M with elements drawn uniformly from [0, 10).

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator, threaded through and returned for reproducibility.
    shapeM : tuple(int, int)
        Shape (p,n) of the SRS matrix M.

    Returns
    -------
    M : np.array, (p,n)
        Generated SRS matrix.
    rng : np.random.Generator
        Same generator instance, returned for chaining into further generate* calls.
    """

    M = 10 * rng.random(shapeM)

    return M, rng


def generateMeasurements(rng: np.random.Generator, xTrue: np.ndarray, M: np.ndarray, noiseVar: float) -> tuple[np.ndarray, np.random.Generator]:
    """
    Generate synthetic measurements y = Mx (+ Gaussian noise).

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator, threaded through and returned for reproducibility.
    xTrue : np.array, (n,)
        Ground-truth source vector.
    M : np.array, (p,n)
        SRS matrix.
    noiseVar : float
        Variance of the additive Gaussian measurement noise.
        If 0, y is returned noiseless.

    Returns
    -------
    y : np.array, (p,)
        Generated measurements.
    rng : np.random.Generator
        Same generator instance, returned for chaining into further generate* calls.
    """

    yTrue = M @ xTrue
    
    if noiseVar == 0:
        return yTrue, rng
    
    output_y = (yTrue + rng.normal(loc=0, scale=np.sqrt(noiseVar), size=yTrue.shape[0]).reshape(-1))
    return output_y, rng


def generateData(shapeM: tuple[int, int] = (200,36), seed: int = 5641891, noiseVar: float = 0,
                 positive: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a full synthetic dataset (y, M, xTrue).

    Convenience wrapper around generateGroundTruth, generateSRS and generateMeasurements
    using a single seed.

    Parameters
    ----------
    shapeM : tuple(int, int), optional
        Shape (p,n) of the SRS matrix M.
        The default is (200,36).
    seed : int, optional
        Seed for the RNG.
        The default is 5641891.
    noiseVar : float, optional
        Variance of the additive Gaussian measurement noise. If 0, y is noiseless.
        The default is 0.
    positive : bool, optional
        Whether or not to clip negative elements of xTrue to 0.
        The default is True.

    Returns
    -------
    y : np.array, (p,)
        Generated measurements.
    M : np.array, (p,n)
        Generated SRS matrix.
    xTrue : np.array, (n,)
        Generated ground-truth source vector.
    """

    # init RNG with given seed
    rng = np.random.default_rng(seed=seed)
    
    # generate xTrue
    xTrue, rng = generateGroundTruth(rng, shapeM, positive)

    # generate M
    M, rng = generateSRS(rng, shapeM)

    # generate y
    y, rng = generateMeasurements(rng, xTrue, M, noiseVar)

    # return
    return y, M, xTrue


def generateBiasedSRS(rng: np.random.Generator, shapeM: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.random.Generator]:
    """
    Generate a synthetic SRS matrix M together with 3 auxiliary matrices (M1, M2, M3)
    used to construct a biased SRS matrix (M + H1@M1 + H2@M2 + H3@M3).

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator, threaded through and returned for reproducibility.
    shapeM : tuple(int, int)
        Shape (p,n) of the SRS matrices.

    Returns
    -------
    M : np.array, (p,n)
        Generated (unbiased) SRS matrix.
    M1 : np.array, (p,n)
        Generated auxiliary matrix for the first bias axis.
    M2 : np.array, (p,n)
        Generated auxiliary matrix for the second bias axis.
    M3 : np.array, (p,n)
        Generated auxiliary matrix for the third bias axis.
    rng : np.random.Generator
        Same generator instance, returned for chaining into further generate* calls.
    """

    M = 10 * rng.random(shapeM)
    M1 = 10 * rng.random(shapeM)
    M2 = 10 * rng.random(shapeM)
    M3 = 10 * rng.random(shapeM)
    
    return M, M1, M2, M3, rng


def generateBiasedData(H1: np.ndarray, H2: np.ndarray, H3: np.ndarray, shapeM: tuple[int, int] = (200,36),
                      seed: int = 5641891, noiseVar: float = 0,
                      positive: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a full synthetic biased dataset (y, M, M1, M2, M3, xTrue).

    Convenience wrapper around generateGroundTruth, generateBiasedSRS and generateMeasurements;
    measurements are generated from the biased SRS matrix M + H1@M1 + H2@M2 + H3@M3.

    Parameters
    ----------
    H1 : np.array, (p,p)
        Bias correction matrix for the first axis (e.g. horizontal). Assumed diagonal.
    H2 : np.array, (p,p)
        Bias correction matrix for the second axis (e.g. vertical). Should be
        diagonal - see H1.
    H3 : np.array, (p,p)
        Bias correction matrix for the third axis (e.g. temporal). Should be
        diagonal - see H1.
    shapeM : tuple(int, int), optional
        Shape (p,n) of the SRS matrices.
        The default is (200,36).
    seed : int, optional
        Seed for the RNG.
        The default is 5641891.
    noiseVar : float, optional
        Variance of the additive Gaussian measurement noise. If 0, y is noiseless.
        The default is 0.
    positive : bool, optional
        Whether or not to clip negative elements of xTrue to 0.
        The default is True.

    Returns
    -------
    y : np.array, (p,)
        Generated (biased) measurements.
    M : np.array, (p,n)
        Generated SRS matrix.
    M1 : np.array, (p,n)
        Generated auxiliary matrix for the first bias axis.
    M2 : np.array, (p,n)
        Generated auxiliary matrix for the second bias axis.
    M3 : np.array, (p,n)
        Generated auxiliary matrix for the third bias axis.
    xTrue : np.array, (n,)
        Generated ground-truth source vector.
    """

    # init RNG with given seed
    rng = np.random.default_rng(seed=seed)
    
    # generate xTrue
    xTrue, rng = generateGroundTruth(rng, shapeM, positive)

    # generate M
    M, M1, M2, M3, rng = generateBiasedSRS(rng, shapeM)

    # generate y
    y, rng = generateMeasurements(rng, xTrue, M+H1@M1+H2@M2+H3@M3, noiseVar)

    # return
    return y, M, M1, M2, M3, xTrue
