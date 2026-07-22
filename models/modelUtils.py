# imports
import warnings

import numpy as np
from scipy import special
from scipy.stats import truncnorm


def translateMomentsNormalToTruncatedNormalVector(muVec, covDiag, a, b):
    """
    Translation of moments of normal distribution N(muVec, cov), where diag(cov) = covDiag
    To truncated normal distribution moments tN on the interval [a,b]

    Parameters
    ----------
    muVec : np.array, (m,)
        vector of expected value.
    covDiag : np.array, (m,)
        vector of diagonal of covariance matrix.
    a : double/-np.inf
        scalar representing lower bound.
    b : double/+np.inf
        scalar representing upper bound.

    Returns
    -------
    firstMoments : np.array, (m,)
        translated first moments of truncated normal distribution.
    secondMoments : np.array, (m,)
        translated second moments of truncated normal distribution.
    """
    
    # Threshold for stability, changes the calculation if further than threshold
    stabilityConstant = 3
    
    # Calculate alpha and beta for each mu
    alphas = np.divide((a - muVec),np.sqrt(2) * np.sqrt(covDiag))
    betas = np.divide((b - muVec),np.sqrt(2) * np.sqrt(covDiag))
    
    # Check if stable, or unstable due to a or b
    both_stab = np.where((alphas <= stabilityConstant) & (betas >= -stabilityConstant))[0]
    a_unstab = np.where(alphas > stabilityConstant)[0]
    b_unstab = np.where(betas < -stabilityConstant)[0]
    
    # Prep moments
    firstMoments = muVec.copy()
    secondMoments = muVec.copy()
    
    # Stable brench
    if len(both_stab) > 0:
        # Select the stable indexes
        alphas_stab = alphas[both_stab]
        betas_stab = betas[both_stab]
        
        # Calculate normalization factor
        normFactor = np.sqrt(np.pi) * (special.erf(betas_stab) - special.erf(alphas_stab))
        
        # Check if b is +inf to use limit case
        if b != np.inf:
            expBetas = np.exp(-betas_stab * betas_stab)
            scaledExpBetas = b*np.exp(-betas_stab * betas_stab)
        else:
            expBetas = np.zeros_like(betas_stab)
            scaledExpBetas = np.zeros_like(betas_stab)

        # Check if a is -inf to use limit case
        if a != -np.inf:
            expAlphas = np.exp(-alphas_stab * alphas_stab)
            scaledExpAlphas = a*np.exp(-alphas_stab * alphas_stab)
        else:
            expAlphas = np.zeros_like(alphas_stab)
            scaledExpAlphas = np.zeros_like(alphas_stab)
        
        # Temp variables
        phis = np.sqrt(2) * (expBetas - expAlphas) / normFactor
        kappas = np.sqrt(2) * (scaledExpBetas - scaledExpAlphas) / normFactor
        
        # Calculate moments of tN
        firstMoments[both_stab] = (muVec[both_stab] - np.sqrt(covDiag[both_stab]) * phis)
        secondMoments[both_stab] = (covDiag[both_stab] + muVec[both_stab]*firstMoments[both_stab] - np.sqrt(covDiag[both_stab]) * kappas)
    
    # UNSTABLE brenches use Taylor Expansion for numerical stability
    # Unstable brench b, a not inf
    if len(b_unstab) > 0 and a != np.inf:
        # Uses expansion for more stable results
        firstMoments[b_unstab] = b - covDiag[b_unstab] / muVec[b_unstab]\
            - (b*covDiag[b_unstab]) / (muVec[b_unstab]**2)\
            - (b**2 * covDiag[b_unstab] - 2 * covDiag[b_unstab]**2) / (muVec[b_unstab]**3)
        secondMoments[b_unstab] = b**2 - (2 * b * covDiag[b_unstab]) / muVec[b_unstab]\
            + (2 * covDiag[b_unstab]**2 - 2 * b**2 * covDiag[b_unstab]) / (muVec[b_unstab]**2)
    
    # Unstable brench b, a is inf
    if len(b_unstab) > 0 and a == np.inf:
        # Uses expansion for more stable results
        firstMoments[b_unstab] = b**2 - np.sqrt(covDiag[b_unstab]) / muVec[b_unstab]
        secondMoments[b_unstab] = b**2 - 2*b*np.sqrt(covDiag[b_unstab]) / muVec[b_unstab]\
            + (2 * covDiag[b_unstab]**2 - 2 * b**2 * covDiag[b_unstab])/(muVec[b_unstab]**2)
    
    # Unstable brench a, b not -inf
    if len(a_unstab) > 0 and b != -np.inf:
        # Uses expansion for more stable results
        firstMoments[a_unstab] = a - covDiag[a_unstab] / muVec[a_unstab]\
            - (a*covDiag[a_unstab]) / (muVec[a_unstab]**2)\
            - (a**2 * covDiag[a_unstab] - 2 * covDiag[a_unstab]**2) / (muVec[a_unstab]**3)
        secondMoments[a_unstab] = a**2 - (2 * a * covDiag[a_unstab]) / muVec[a_unstab]\
            + (2 * covDiag[a_unstab]**2 - 2 * a**2 * covDiag[a_unstab]) / (muVec[a_unstab]**2)
    
    # Unstable brench, b is -inf
    if len(a_unstab) > 0 and b == -np.inf:
        # Uses expansion for more stable results
        firstMoments[a_unstab] = a**2 - np.sqrt(covDiag[a_unstab]) / muVec[a_unstab]
        secondMoments[a_unstab] = a**2 - 2*a*np.sqrt(covDiag[a_unstab]) / muVec[a_unstab]\
            + (2 * covDiag[a_unstab]**2 - 2 * a**2 * covDiag[a_unstab])/(muVec[a_unstab]**2)
    
    # Last correction - set values outside of [a,b] to a or b
    # Correct b outside of bounds
    # TODO check if .size works!!!
    b_wrong = firstMoments > b
    if np.any(b_wrong):
        firstMoments[b_wrong] = b
        secondMoments[b_wrong] = np.abs(b)
    
    # Correct a outside of bounds
    a_wrong = firstMoments < a
    if np.any(a_wrong.size):
        firstMoments[a_wrong] = a
        secondMoments[a_wrong] = np.abs(a)
    
    return firstMoments, secondMoments


def normalToPositive(muVec, covDiag):
    """
    Translation of moments of normal distribution N(muVec, cov), where diag(cov) = covDiag
    To truncated normal distribution moments tN on the interval [0, +inf)
    Wrapper for convinence for a=0 and b=+inf.

    Parameters
    ----------
    muVec : np.array, (m,)
        vector of expected value.
    covDiag : np.array, (m,)
        vector of diagonal of covariance matrix.

    Returns
    -------
    firstMoments : np.array, (m,)
        translated first moments of truncated normal distribution.
    secondMoments : np.array, (m,)
        translated second moments of truncated normal distribution.
    """
    
    return translateMomentsNormalToTruncatedNormalVector(muVec, covDiag, 0, np.inf)


def clip_covariance_diag(sigma_hat: np.ndarray, mode: str,
                          floor: float = np.finfo(float).tiny) -> np.ndarray:
    """
    Floors the diagonal of a covariance matrix at `floor`.

    sigma_hat is normally computed as the inverse of a PD precision matrix, so its diagonal
    is mathematically guaranteed to be positive; on an ill-conditioned precision matrix,
    np.linalg.inv can still return tiny negative entries, which then produce NaNs wherever
    the diagonal is later passed to np.sqrt (e.g. positivity enforcement, predict()).

    Parameters
    ----------
    sigma_hat : np.array, (m,m)
        Covariance matrix whose diagonal should be non-negative.
    mode : {"warn", "silent", "off"}
        "warn" clips and raises a RuntimeWarning if any entry was below `floor`.
        "silent" clips the same way without warning.
        "off" returns sigma_hat unchanged.
    floor : double, optional
        Value the diagonal is floored at.
        The default is the smallest representable positive float64.

    Raises
    ------
    ValueError
        If mode is not one of "warn", "silent", "off".

    Returns
    -------
    sigma_hat : np.array, (m,m)
        Same matrix, with its diagonal clipped in-place according to mode.
    """

    if mode == "off":
        return sigma_hat
    if mode not in ("warn", "silent"):
        raise ValueError(f"Unknown covariance_clip_mode '{mode}'; expected one of 'warn', 'silent', 'off'.")

    diag_idx = np.diag_indices_from(sigma_hat)
    diag_values = sigma_hat[diag_idx]
    below_floor = diag_values < floor

    if np.any(below_floor):
        if mode == "warn":
            warnings.warn(
                f"Covariance diagonal had {np.sum(below_floor)} entry/entries below "
                f"{floor:g} (likely from inverting an ill-conditioned precision matrix); "
                "clipped to remain non-negative.",
                RuntimeWarning, stacklevel=3,
            )
        sigma_hat[diag_idx] = np.maximum(diag_values, floor)

    return sigma_hat

# ---

def positivity_sigma_correction(muHat, varHat, varHatPrep):
    """
    Uses heuristic estimation of the second moment of multivariate truncated normal.
    Heuristic corrects for sigma being taken from truncated normal distribution and not multivariate.
    
    Introduced at: https://doi.org/10.1016/j.cviu.2015.11.010

    Parameters
    ----------
    muHat : np.array, (m,)
        firstMoments from translateMomentsNormalToTruncatedNormalVector.
    varHat : np.array, (m,m)
        covariance matrix constructed from moments from translateMomentsNormalToTruncatedNormalVector.
    varHatPrep : np.array, (m,m)
        original covariance matrix (input to translateMomentsNormalToTruncatedNormalVector).

    Returns
    -------
    sm_hat : np.array, (m, m)
        matrix corrected for sigma of the second moment.
    """
    
    mult_factor = np.diag(np.sqrt(np.divide(np.diag(varHat), np.diag(varHatPrep))))
    new_si = mult_factor @ varHatPrep @ mult_factor

    sm_hat = np.outer(muHat, muHat) + new_si
    return sm_hat

# ---


def trimZerosMat(matIn, indexMat):
    """
    Trims zero rows and columns of indexMat from matrix.
    Reducing shape by the number of rows/columns constaing all zeros in indexMat.

    Parameters
    ----------
    matIn : np.array, (m,n)
        matrix to cut zero rows and cols in.
    indexMat : np.array, (m,n)
        matrix where zero rows and cols are located in.

    Returns
    -------
    newMat : np.array, (m-zeroRows,n-zeroCols)
        matrix with zero rows and cols cut.
    """
    
    nonZeroRows = np.any(indexMat != 0, axis=1)
    nonZeroCols = np.any(indexMat != 0, axis=0)
    return matIn[np.ix_(nonZeroRows,nonZeroCols)]


def trimZerosMatAndPsi(matIn, psiDiagIn, indexMat):
    """
    Wrapper around trimZerosMat for convinence.
    Trims zero rows and columns of indexMat from matrix matIn and psiDiagIn.
    Reducing shape by the number of rows/columns constaing all zeros in indexMat.

    Parameters
    ----------
    matIn : np.array, (m,n)
        matrix to cut zero rows and cols in.
    psiDiagIn : np.array, (m,n)
        matrix to cut zero rows and cols in.
    indexMat : np.array, (m,n)
        matrix where zero rows and cols are located in.

    Returns
    -------
    newMat1 : np.array, (m-zeroRows,n-zeroCols)
        matIn with zero rows and cols cut.
    newMat2 : np.array, (m-zeroRows,n-zeroCols)
        psiDiagIn with zero rows and cols cut.
    """
    
    return trimZerosMat(matIn,indexMat),trimZerosMat(psiDiagIn,indexMat)


def expandTrimmedMat(matIn,indexMat):
    """
    Expands trimmed matrix matIn by zero rows and cols from indexMat.
    Inverse to trimZerosMat.
    If matIn was trimmed using trimZeros, this recovers the original matrix.

    Parameters
    ----------
    matIn : np.array, (m-zeroRows,n-zeroCols)
        matrix with zero rows and cols cut.
    indexMat : np.array, (m,n)
        matrix where zero rows and cols are located in.

    Returns
    -------
    outMat : np.array, (m,n)
        matrix with zero rows and cols present again.
    """
    
    outMat = np.zeros_like(indexMat)
    nonZeroRows = np.any(indexMat != 0, axis=1)
    nonZeroCols = np.any(indexMat != 0, axis=0)
    outMat[np.ix_(nonZeroRows,nonZeroCols)] = matIn
    return outMat

# ---
# TODO hodit vejš

def calculateBounds(a,b,loc,scale):
    """
    Recalculate bounds for sampling from tN in scipy.

    Parameters
    ----------
    a : double
        lower bound of tN.
    b : double
        upper bound of tN.
    loc : double
        location.
    scale : double
        scale.

    Returns
    -------
    aOut : double
        recalculated bount compatible with scipy.
    bOut : double
        recalculated bount compatible with scipy.
    """
    
    aOut = (a-loc)/scale
    bOut = (b-loc)/scale
    return aOut,bOut


def truncnormSampling(mu, sd, a=0, b=np.inf):
    """
    Sample from tN(mu, sd, [a,b]) using scipy.
    Takes raw bounds and recalculates to match scipy.
    Default matches tN(mu, sd, [0, +inf])

    Parameters
    ----------
    mu : double
        first moment of normal distribution/location.
    sd : double
        standard deviation/scale.
    a : double
        lower bound of tN. Default 0.
    b : double
        upper bound of tN. Default np.inf.

    Returns
    -------
    sampleTN : double
        sample from scipy's truncnorm tN(mu, sd, [a, b]).
    """
    
    a,b = calculateBounds(a,b,mu,sd)
    
    sampleTN = truncnorm.rvs(a,b,mu,sd)
    
    return sampleTN

# ---

def precompute_active_indexes(indexL):
    """
    Precomputes active indexes used for more efficient calculations inside BiasCorr.

    Parameters
    ----------
    indexL : np.array (p,p)
        square lower diagonal matrix (with 0s on diagonal).

    Returns
    -------
    active_rows_indexes_with_diag : list
        indexes of active rows + diagonal element.
    active_rows_indexes : list
        indexes of active rows.
    active_rows_indexes_relative : list
        indexes of relative indexes.
    """
    
    active_rows_indexes_with_diag = []
    active_rows_indexes = []
    active_rows_indexes_relative   = []
    
    for col in range(indexL.shape[0] - 1):
        local_active = np.where(indexL[col:, col])[0]
        global_active = local_active + col
        
        off_rows  = global_active[global_active > col]
        local_off = off_rows - (col + 1)
        
        active_rows_indexes_with_diag.append(global_active)
        active_rows_indexes.append(off_rows)
        active_rows_indexes_relative.append(local_off)
    
    return active_rows_indexes_with_diag, active_rows_indexes, active_rows_indexes_relative


def int_distance_broad(a1, b1, a2, b2):
    """
    Function for ElasticGPBilinear.
    Distance between intervals <a1, b1> and <a2, b2>. For definition see Appendinx A of the papper.
    
    :param a1: Vector of interval starts for first set of intervals, shape (number of intervals)x(1)
    :param b1: Vector of interval ends for first set of intervals, shape (number of intervals)x(1)
    :param a2: Vector of interval starts for second set of intervals, shape (1)x(number of intervals)
    :param b2: Vector of interval ends for second set of intervals, shape (1)x(number of intervals)
    """
    # Case: a1 < a2
    case1 = a1 < a2
    case1_no_overlap = case1 & (b1 <= a2)
    case1_overlap    = case1 & ~(b1 <= a2)

    # Case: a2 <= a1
    case2 = ~case1
    case2_no_overlap = case2 & (b2 <= a1)
    case2_overlap    = case2 & ~(b2 <= a1)

    # Initialize outputs
    iou_dist = np.zeros_like(a2)
    euc_dist = np.zeros_like(a2)

    # Fill per case
    iou_dist[case1_overlap] = (np.minimum(b1, b2[case1_overlap]) - a2[case1_overlap]) / \
                            (np.maximum(b1, b2[case1_overlap]) - a1)
    euc_dist[case1_no_overlap] = a2[case1_no_overlap] - b1

    iou_dist[case2_overlap] = (np.minimum(b1, b2[case2_overlap]) - a1) / \
                            (np.maximum(b1, b2[case2_overlap]) - a2[case2_overlap])
    euc_dist[case2_no_overlap] = a1 - b2[case2_no_overlap]

    return ((1 - iou_dist) + euc_dist) / 2


def interval_distance_matrix(intervals1, intervals2):
    """
    Function for ElasticGPBilinear.
    Compute RBF kernel between intervals using custom L2 indicator distance.

    intervals: (N, 2) torch tensor
    intervals2: (M, 2) torch tensor
    """
    if (intervals1.ndim != 2) or (intervals2.ndim != 2):
        raise ValueError("Intervals array needs to be two-dimensional.")

    if intervals1.shape[1] != 2:
        _intervals1 = intervals1.reshape(-1, 1)
    else:
        _intervals1 = intervals1.copy()
    if intervals2.shape[1] != 2:
        _intervals2 = intervals2.reshape(-1, 1)
    else:
        _intervals2 = intervals2.copy()
    
    N1 = _intervals1.shape[0]
    N2 = _intervals2.shape[0]
    dist_matrix = np.zeros((N1, N2))
    for i in range(N1):
        dist_matrix[i, :] = int_distance_broad(_intervals1[i, 0], _intervals1[i, 1], _intervals2[:, 0], _intervals2[:, 1])

    return dist_matrix


def gradFwd(x):
    """
    Forward finite-difference operator D (1D, zero boundary).

    Ported from: blinddeconv_mex/@TVOP/private/D.m (1D branch).
    D(x)[i] = x[i+1] - x[i] for i < n-1, D(x)[n-1] = 0.

    Parameters
    ----------
    x : np.array, (n,)
        Vector to difference.

    Returns
    -------
    np.array, (n,)
        Forward difference of x.
    """

    d = np.empty_like(x)
    d[:-1] = x[1:] - x[:-1]
    d[-1] = 0.0
    return d


def gradAdj(y):
    """
    Adjoint of gradFwd, D^T.

    Ported from: blinddeconv_mex/@TVOP/private/adjD.m (adjDx branch, column-vector case).

    Parameters
    ----------
    y : np.array, (n,)
        Vector to apply the adjoint difference operator to.

    Returns
    -------
    np.array, (n,)
        D^T y.
    """

    d = np.empty_like(y)
    d[0] = -y[0]
    d[1:-1] = y[:-2] - y[1:-1]
    d[-1] = y[-2]
    return d

# ---


def distance_matrix(X1, X2):
    """
    Function for ElasticGPBilinear.
    Computes the  squared distance matrix between points in X1 and X2.
    
    :param X1: tensor of coordinates of first set of points, shape (number of points)x(4)
                where the second dimension is (longitude, latitude, start of time interval, end of time interval)
    :param X2: tensor of coordinates of second set of points, shape (number of points)x(4) 
                where the second dimension is (longitude, latitude, start of time interval, end of time interval)
    """
    int_dist = interval_distance_matrix(X1[:, 2:4], X2[:, 2:4])**2 #distance between time intervals
    diff = X1[:, None, 0:2] - X2[None, :, 0:2]   
    point_dist = (diff ** 2).sum(-1)             


    return int_dist + point_dist   

