# imports
import warnings

import numpy as np
from scipy import special
from scipy.stats import truncnorm
from scipy.optimize import minimize_scalar


def translateMomentsNormalToTruncatedNormalVector(mu_vec: np.ndarray, cov_diag: np.ndarray,
                                                   a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Translation of moments of normal distribution N(mu_vec, cov), where diag(cov) = cov_diag
    To truncated normal distribution moments tN on the interval [a,b]

    Parameters
    ----------
    mu_vec : np.array, (n,)
        vector of expected value.
    cov_diag : np.array, (n,)
        vector of diagonal of covariance matrix.
    a : double/-np.inf
        scalar representing lower bound.
    b : double/+np.inf
        scalar representing upper bound.

    Returns
    -------
    firstMoments : np.array, (n,)
        translated first moments of truncated normal distribution.
    secondMoments : np.array, (n,)
        translated second moments of truncated normal distribution.
    """

    # Threshold for stability, changes the calculation if further than threshold
    stabilityConstant = 3
    
    # Calculate alpha and beta for each mu
    alphas = np.divide((a - mu_vec),np.sqrt(2) * np.sqrt(cov_diag))
    betas = np.divide((b - mu_vec),np.sqrt(2) * np.sqrt(cov_diag))
    
    # Check if stable, or unstable due to a or b
    both_stab = np.where((alphas <= stabilityConstant) & (betas >= -stabilityConstant))[0]
    a_unstab = np.where(alphas > stabilityConstant)[0]
    b_unstab = np.where(betas < -stabilityConstant)[0]
    
    # Prep moments
    firstMoments = mu_vec.copy()
    secondMoments = mu_vec.copy()
    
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
        firstMoments[both_stab] = (mu_vec[both_stab] - np.sqrt(cov_diag[both_stab]) * phis)
        secondMoments[both_stab] = (cov_diag[both_stab] + mu_vec[both_stab]*firstMoments[both_stab] - np.sqrt(cov_diag[both_stab]) * kappas)
    
    # UNSTABLE brenches use Taylor Expansion for numerical stability
    # # Unstable brench b, a not inf
    # if len(b_unstab) > 0 and a != np.inf:
    #     # Uses expansion for more stable results
    #     firstMoments[b_unstab] = b - cov_diag[b_unstab] / mu_vec[b_unstab]\
    #         - (b*cov_diag[b_unstab]) / (mu_vec[b_unstab]**2)\
    #         - (b**2 * cov_diag[b_unstab] - 2 * cov_diag[b_unstab]**2) / (mu_vec[b_unstab]**3)
    #     secondMoments[b_unstab] = b**2 - (2 * b * cov_diag[b_unstab]) / mu_vec[b_unstab]\
    #         + (2 * cov_diag[b_unstab]**2 - 2 * b**2 * cov_diag[b_unstab]) / (mu_vec[b_unstab]**2)
    #
    # # Unstable brench b, a is inf
    # if len(b_unstab) > 0 and a == np.inf:
    #     # Uses expansion for more stable results
    #     firstMoments[b_unstab] = b**2 - np.sqrt(cov_diag[b_unstab]) / mu_vec[b_unstab]
    #     secondMoments[b_unstab] = b**2 - 2*b*np.sqrt(cov_diag[b_unstab]) / mu_vec[b_unstab]\
    #         + (2 * cov_diag[b_unstab]**2 - 2 * b**2 * cov_diag[b_unstab])/(mu_vec[b_unstab]**2)
    #
    # # Unstable brench a, b not -inf
    # if len(a_unstab) > 0 and b != -np.inf:
    #     # Uses expansion for more stable results
    #     firstMoments[a_unstab] = a - cov_diag[a_unstab] / mu_vec[a_unstab]\
    #         - (a*cov_diag[a_unstab]) / (mu_vec[a_unstab]**2)\
    #         - (a**2 * cov_diag[a_unstab] - 2 * cov_diag[a_unstab]**2) / (mu_vec[a_unstab]**3)
    #     secondMoments[a_unstab] = a**2 - (2 * a * cov_diag[a_unstab]) / mu_vec[a_unstab]\
    #         + (2 * cov_diag[a_unstab]**2 - 2 * a**2 * cov_diag[a_unstab]) / (mu_vec[a_unstab]**2)
    #
    # # Unstable brench, b is -inf
    # if len(a_unstab) > 0 and b == -np.inf:
    #     # Uses expansion for more stable results
    #     firstMoments[a_unstab] = a**2 - np.sqrt(cov_diag[a_unstab]) / mu_vec[a_unstab]
    #     secondMoments[a_unstab] = a**2 - 2*a*np.sqrt(cov_diag[a_unstab]) / mu_vec[a_unstab]\
    #         + (2 * cov_diag[a_unstab]**2 - 2 * a**2 * cov_diag[a_unstab])/(mu_vec[a_unstab]**2)

    # TODO check updated version - not sure where does the b != -np.inf come from
    if len(b_unstab) > 0:
        # Uses expansion for more stable results
        firstMoments[b_unstab] = b - cov_diag[b_unstab] / mu_vec[b_unstab]\
            - (b*cov_diag[b_unstab]) / (mu_vec[b_unstab]**2)\
            - (b**2 * cov_diag[b_unstab] - 2 * cov_diag[b_unstab]**2) / (mu_vec[b_unstab]**3)
        secondMoments[b_unstab] = b**2 - (2 * b * cov_diag[b_unstab]) / mu_vec[b_unstab]\
            + (2 * cov_diag[b_unstab]**2 - 2 * b**2 * cov_diag[b_unstab]) / (mu_vec[b_unstab]**2)

    if len(a_unstab) > 0:
        # Uses expansion for more stable results
        firstMoments[a_unstab] = a - cov_diag[a_unstab] / mu_vec[a_unstab]\
            - (a*cov_diag[a_unstab]) / (mu_vec[a_unstab]**2)\
            - (a**2 * cov_diag[a_unstab] - 2 * cov_diag[a_unstab]**2) / (mu_vec[a_unstab]**3)
        secondMoments[a_unstab] = a**2 - (2 * a * cov_diag[a_unstab]) / mu_vec[a_unstab]\
            + (2 * cov_diag[a_unstab]**2 - 2 * a**2 * cov_diag[a_unstab]) / (mu_vec[a_unstab]**2)
    
    # Last correction - set values outside of [a,b] to a or b
    # Correct b outside of bounds
    b_wrong = firstMoments > b
    if np.any(b_wrong):
        firstMoments[b_wrong] = b
        secondMoments[b_wrong] = np.abs(b)
    
    # Correct a outside of bounds
    a_wrong = firstMoments < a
    if np.any(a_wrong):
        firstMoments[a_wrong] = a
        secondMoments[a_wrong] = np.abs(a)
    
    return firstMoments, secondMoments


def normalToPositive(mu_vec: np.ndarray, cov_diag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Translation of moments of normal distribution N(mu_vec, cov), where diag(cov) = cov_diag
    To truncated normal distribution moments tN on the interval [0, +inf)
    Wrapper for convinence for a=0 and b=+inf.

    Parameters
    ----------
    mu_vec : np.array, (n,)
        vector of expected value.
    cov_diag : np.array, (n,)
        vector of diagonal of covariance matrix.

    Returns
    -------
    firstMoments : np.array, (n,)
        translated first moments of truncated normal distribution.
    secondMoments : np.array, (n,)
        translated second moments of truncated normal distribution.
    """

    return translateMomentsNormalToTruncatedNormalVector(mu_vec, cov_diag, 0, np.inf)


def clipCovarianceDiag(sigma_hat: np.ndarray, mode: str,
                          floor: float = np.finfo(float).tiny) -> np.ndarray:
    """
    Floors the diagonal of a covariance matrix at `floor`.

    sigma_hat is normally computed as the inverse of a PD precision matrix, so its diagonal
    is mathematically guaranteed to be positive; on an ill-conditioned precision matrix,
    np.linalg.inv can still return tiny negative entries, which then produce NaNs wherever
    the diagonal is later passed to np.sqrt (e.g. positivity enforcement, predict()).

    Parameters
    ----------
    sigma_hat : np.array, (n,n)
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
    sigma_hat : np.array, (n,n)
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

def positivitySigmaCorrection(mu_hat: np.ndarray, var_hat: np.ndarray, var_hat_prep: np.ndarray) -> np.ndarray:
    """
    Uses heuristic estimation of the second moment of multivariate truncated normal.
    Heuristic corrects for sigma being taken from truncated normal distribution and not multivariate.
    
    Introduced at: https://doi.org/10.1016/j.cviu.2015.11.010

    Parameters
    ----------
    mu_hat : np.array, (n,)
        firstMoments from translateMomentsNormalToTruncatedNormalVector.
    var_hat : np.array, (n,n)
        covariance matrix constructed from moments from translateMomentsNormalToTruncatedNormalVector.
    var_hat_prep : np.array, (n,n)
        original covariance matrix (input to translateMomentsNormalToTruncatedNormalVector).

    Returns
    -------
    sm_hat : np.array, (n, n)
        matrix corrected for sigma of the second moment.
    """
    
    mult_factor = np.diag(np.sqrt(np.divide(np.diag(var_hat), np.diag(var_hat_prep))))
    new_si = mult_factor @ var_hat_prep @ mult_factor

    sm_hat = np.outer(mu_hat, mu_hat) + new_si
    return sm_hat

# ---


def trimZerosMat(mat_in: np.ndarray, index_mat: np.ndarray) -> np.ndarray:
    """
    Trims zero rows and columns of index_mat from matrix.
    Reducing shape by the number of rows/columns constaing all zeros in index_mat.

    Parameters
    ----------
    mat_in : np.array, (m,n)
        matrix to cut zero rows and cols in.
    index_mat : np.array, (m,n)
        matrix where zero rows and cols are located in.

    Returns
    -------
    newMat : np.array, (m-zeroRows,n-zeroCols)
        matrix with zero rows and cols cut.
    """
    
    nonZeroRows = np.any(index_mat != 0, axis=1)
    nonZeroCols = np.any(index_mat != 0, axis=0)
    return mat_in[np.ix_(nonZeroRows,nonZeroCols)]


def trimZerosMatAndPsi(mat_in: np.ndarray, psi_diag_in: np.ndarray,
                        index_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Wrapper around trimZerosMat for convinence.
    Trims zero rows and columns of index_mat from matrix mat_in and psi_diag_in.
    Reducing shape by the number of rows/columns constaing all zeros in index_mat.

    Parameters
    ----------
    mat_in : np.array, (m,n)
        matrix to cut zero rows and cols in.
    psi_diag_in : np.array, (m,n)
        matrix to cut zero rows and cols in.
    index_mat : np.array, (m,n)
        matrix where zero rows and cols are located in.

    Returns
    -------
    newMat1 : np.array, (m-zeroRows,n-zeroCols)
        mat_in with zero rows and cols cut.
    newMat2 : np.array, (m-zeroRows,n-zeroCols)
        psi_diag_in with zero rows and cols cut.
    """
    
    return trimZerosMat(mat_in,index_mat),trimZerosMat(psi_diag_in,index_mat)


def expandTrimmedMat(mat_in: np.ndarray, index_mat: np.ndarray) -> np.ndarray:
    """
    Expands trimmed matrix mat_in by zero rows and cols from index_mat.
    Inverse to trimZerosMat.
    If mat_in was trimmed using trimZeros, this recovers the original matrix.

    Parameters
    ----------
    mat_in : np.array, (m-zeroRows,n-zeroCols)
        matrix with zero rows and cols cut.
    index_mat : np.array, (m,n)
        matrix where zero rows and cols are located in.

    Returns
    -------
    outMat : np.array, (m,n)
        matrix with zero rows and cols present again.
    """
    
    outMat = np.zeros_like(index_mat)
    nonZeroRows = np.any(index_mat != 0, axis=1)
    nonZeroCols = np.any(index_mat != 0, axis=0)
    outMat[np.ix_(nonZeroRows,nonZeroCols)] = mat_in
    return outMat

# ---
# TODO hodit vejš

def calculateBounds(a: float, b: float, loc: float, scale: float) -> tuple[float, float]:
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


def truncnormSampling(mu: float, sd: float, a: float = 0, b: float = np.inf) -> float:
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

def precomputeActiveIndexes(index_L: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """
    Precomputes active indexes used for more efficient calculations inside ElasticBilinearModel.

    Parameters
    ----------
    index_L : np.array (p,p)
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
    
    for col in range(index_L.shape[0] - 1):
        local_active = np.where(index_L[col:, col])[0]
        global_active = local_active + col
        
        off_rows  = global_active[global_active > col]
        local_off = off_rows - (col + 1)
        
        active_rows_indexes_with_diag.append(global_active)
        active_rows_indexes.append(off_rows)
        active_rows_indexes_relative.append(local_off)
    
    return active_rows_indexes_with_diag, active_rows_indexes, active_rows_indexes_relative


def intDistanceBroad(a1: float, b1: float, a2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """
    Function for ElasticGPBilinear.
    Distance between intervals <a1, b1> and <a2, b2>. For definition see Appendix A of the paper.

    Parameters
    ----------
    a1 : float
        Start of the (single) first interval.
    b1 : float
        End of the (single) first interval.
    a2 : np.array, (n,)
        Vector of interval starts for the second set of intervals.
    b2 : np.array, (n,)
        Vector of interval ends for the second set of intervals.

    Returns
    -------
    np.array, (n,)
        Distance between <a1, b1> and each interval in the second set.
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


def intervalDistanceMatrix(intervals1: np.ndarray, intervals2: np.ndarray) -> np.ndarray:
    """
    Function for ElasticGPBilinear.
    Compute RBF kernel between intervals using custom L2 indicator distance.

    Parameters
    ----------
    intervals1 : np.array, (N, 2)
        First set of intervals.
    intervals2 : np.array, (M, 2)
        Second set of intervals.

    Returns
    -------
    np.array, (N, M)
        Pairwise interval distance matrix.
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
        dist_matrix[i, :] = intDistanceBroad(_intervals1[i, 0], _intervals1[i, 1], _intervals2[:, 0], _intervals2[:, 1])

    return dist_matrix


def gradFwd(x: np.ndarray) -> np.ndarray:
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


def gradAdj(y: np.ndarray) -> np.ndarray:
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


def csvd(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compact singular value decomposition: A = U @ diag(s) @ V.T, with U (p,k),
    s (k,) descending, k = min(p,m). V is not returned since gcv() (the only
    caller in this toolbox) never needs it.

    Ported from: blinddeconv_mex/regu/csvd.m (P.C. Hansen, IMM, 06/22/93) --
    reimplemented directly via np.linalg.svd's economy-size decomposition rather
    than porting Hansen's m>=n / m<n branching by hand, since full_matrices=False
    already handles both cases.

    Parameters
    ----------
    A : np.array, (p,m)
        Matrix to decompose.

    Returns
    -------
    U : np.array, (p,k)
        Left singular vectors, k = min(p,m).
    s : np.array, (k,)
        Singular values, descending.
    """

    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U, s


def gcvfun(lam: float, s2: np.ndarray, beta: np.ndarray, delta0: float, mn: int) -> float:
    """
    GCV function value at a given Tikhonov regularization parameter.

    Ported from: blinddeconv_mex/regu/gcvfun.m (P.C. Hansen), the 5-argument
    (non-dsvd) branch: f = lam^2/(s2+lam^2), G = (||f*beta||^2+delta0)/(mn+sum(f))^2.

    Parameters
    ----------
    lam : float
        Candidate regularization parameter.
    s2 : np.array, (k,)
        Squared singular values (from csvd).
    beta : np.array, (k,)
        U.T @ b, the right-hand side projected onto the left singular vectors.
    delta0 : float
        Intrinsic residual (part of ||b||^2 not captured by U's column space).
    mn : int
        m - n, where m is the number of rows of U and n = len(s).

    Returns
    -------
    float
        GCV function value at lam.
    """

    f = (lam ** 2) / (s2 + lam ** 2)
    return (np.linalg.norm(f * beta) ** 2 + delta0) / (mn + np.sum(f)) ** 2


def _gcv_curve(U: np.ndarray, s: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Core GCV computation shared by gcv() and recoverGCVLambdas(): the
    geometric grid of candidate regularization parameters, the GCV function
    value at each, and the grid minimum refined via a bounded 1D search.

    Ported from: blinddeconv_mex/regu/gcv.m (P.C. Hansen, DTU Compute), 'Tikh'
    method (the only one used by ETEX_PAMILT_clean.m).
    Reference: G. Wahba, "Spline Models for Observational Data", SIAM, 1990.

    Parameters
    ----------
    U : np.array, (p,k)
        Left singular vectors from csvd(A).
    s : np.array, (k,)
        Singular values (descending) from csvd(A).
    b : np.array, (p,)
        Right-hand side to fit.

    Returns
    -------
    reg_param : np.array, (200,)
        Geometric grid of candidate regularization parameters, spanning the
        singular value range (descending).
    G : np.array, (200,)
        GCV function value at each reg_param entry.
    reg_min : float
        Regularization parameter (lambda) minimizing the GCV function --
        the grid minimum, refined via a bounded 1D search between its two
        neighboring grid points.
    """

    npoints = 200
    smin_ratio = 16 * np.finfo(float).eps

    m = U.shape[0]
    n = s.shape[0]

    beta = U.T @ b
    beta2 = np.linalg.norm(b) ** 2 - np.linalg.norm(beta) ** 2

    reg_param_min = max(s[-1], s[0] * smin_ratio)
    reg_param = np.geomspace(s[0], reg_param_min, npoints)

    delta0 = beta2 if (m > n and beta2 > 0) else 0.0

    s2 = s ** 2
    mn = m - n

    G = np.array([gcvfun(lam, s2, beta, delta0, mn) for lam in reg_param])
    min_i = int(np.argmin(G))

    lo = reg_param[min(min_i + 1, npoints - 1)]
    hi = reg_param[max(min_i - 1, 0)]
    result = minimize_scalar(gcvfun, bounds=(lo, hi), method="bounded",
                              args=(s2, beta, delta0, mn))

    return reg_param, G, float(result.x)


def gcv(U: np.ndarray, s: np.ndarray, b: np.ndarray) -> float:
    """
    Generalized Cross-Validation (GCV) parameter choice for Tikhonov
    regularization: finds the regularization parameter minimizing
              ||A*x - b||^2
        G = -------------------
            (trace(I - A*A_I))^2
    over a geometric grid of candidates spanning the singular value range, then
    refines the grid minimum with a bounded 1D search.

    Parameters
    ----------
    U : np.array, (p,k)
        Left singular vectors from csvd(A).
    s : np.array, (k,)
        Singular values (descending) from csvd(A).
    b : np.array, (p,)
        Right-hand side to fit.

    Returns
    -------
    float
        Regularization parameter (lambda) minimizing the GCV function.
    """

    _, _, reg_min = _gcv_curve(U, s, b)
    return reg_min


def recoverGCVLambdas(M: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Recover the full GCV curve (candidate lambdas + GCV values) for M, b --
    for inspection/plotting (see general_utils.viz_tools.plot_gcv, which just
    plots what this returns) rather than only the selected minimum (gcv()).

    Bakes in csvd(M) internally, like lambdaGCVPAMILT and plot_gcv, so only
    M (not a prior csvd() call) needs to be passed in. Uses the exact same
    underlying computation as gcv() (both call _gcv_curve) -- calling this and
    gcv() on the same (M, b) is guaranteed to agree, unlike two independently
    written implementations that could silently drift apart.

    Parameters
    ----------
    M : np.array, (p,n)
        System matrix (e.g. M_PAMILT).
    b : np.array, (p,)
        Right-hand side to fit (e.g. y).

    Returns
    -------
    reg_param : np.array, (200,)
        Geometric grid of candidate regularization parameters, spanning the
        singular value range (descending).
    G : np.array, (200,)
        GCV function value at each reg_param entry.
    reg_min : float
        Regularization parameter (lambda) minimizing the GCV function --
        matches what gcv(*csvd(M), b) would return.
    """

    U, s = csvd(M)
    return _gcv_curve(U, s, b.reshape(-1))


def distanceMatrix(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    """
    Function for ElasticGPBilinear.
    Computes the squared distance matrix between points in X1 and X2.

    Parameters
    ----------
    X1 : np.array, (N, 4)
        Coordinates of the first set of points: (longitude, latitude, start
        of time interval, end of time interval) per row.
    X2 : np.array, (M, 4)
        Coordinates of the second set of points, same layout as X1.

    Returns
    -------
    np.array, (N, M)
        Squared distance matrix between X1 and X2.
    """

    int_dist = intervalDistanceMatrix(X1[:, 2:4], X2[:, 2:4])**2 #distance between time intervals
    diff = X1[:, None, 0:2] - X2[None, :, 0:2]
    point_dist = (diff ** 2).sum(-1)


    return int_dist + point_dist

# ---


class MinMaxScaler:
    """
    Function for ElasticGPBilinear.
    Minimal re-implementation of sklearn.preprocessing.MinMaxScaler's
    fit/transform/inverse_transform/data_range_ subset (default feature_range
    of [0, 1]), scaling each column independently via (x - min) / (max - min).
    Introduced so elastic_gp_bilinear_model.py -- the only place in the toolbox
    that used sklearn -- doesn't need it as a dependency for this one trivial
    transform.

    Attributes
    ----------
    data_min_ : np.array, (n_features,)
        Per-column minimum seen during fit.
    data_max_ : np.array, (n_features,)
        Per-column maximum seen during fit.
    data_range_ : np.array, (n_features,)
        data_max_ - data_min_, with 0s replaced by 1 to avoid division by
        zero for a constant column.
    """

    def __init__(self) -> None:
        self.data_min_ = None
        self.data_max_ = None
        self.data_range_ = None


    def fit(self, X: np.ndarray) -> "MinMaxScaler":
        """
        Compute the per-column min/max used to scale X to [0, 1].

        Parameters
        ----------
        X : np.array, (n_samples, n_features)
            Data to fit the scaler on.

        Returns
        -------
        MinMaxScaler
            self.
        """

        X = np.asarray(X, dtype=float)
        self.data_min_ = X.min(axis=0)
        self.data_max_ = X.max(axis=0)
        data_range = self.data_max_ - self.data_min_
        self.data_range_ = np.where(data_range == 0, 1.0, data_range)
        return self


    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Scale X to [0, 1] using the min/max computed by fit().

        Parameters
        ----------
        X : np.array, (n_samples, n_features)
            Data to scale.

        Returns
        -------
        np.array, (n_samples, n_features)
            Scaled data.
        """

        X = np.asarray(X, dtype=float)
        return (X - self.data_min_) / self.data_range_


    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Equivalent to fit(X) followed by transform(X).

        Parameters
        ----------
        X : np.array, (n_samples, n_features)
            Data to fit the scaler on and scale.

        Returns
        -------
        np.array, (n_samples, n_features)
            Scaled data.
        """

        return self.fit(X).transform(X)


    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Undo transform(): map [0, 1]-scaled data back to the original scale.

        Parameters
        ----------
        X : np.array, (n_samples, n_features)
            Scaled data to map back.

        Returns
        -------
        np.array, (n_samples, n_features)
            Data in the original scale.
        """

        X = np.asarray(X, dtype=float)
        return X * self.data_range_ + self.data_min_

