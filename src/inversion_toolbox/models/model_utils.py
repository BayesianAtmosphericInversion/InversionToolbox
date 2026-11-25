"""
Model-agnostic utility math: truncated normal moments and sampling, covariance clipping,
matrix trimming/padding, TV operators, GCV and distance utilities.
"""

# imports
import warnings

import numpy as np
from scipy import special
from scipy.stats import truncnorm
from scipy.optimize import minimize_scalar


def _mills_tails(alpha : float, depth : int = 60):
    """
    T1 = lambda(alpha) - alpha,  T2 = 2/(alpha + 3/(alpha + ...)),
    from the Laplace continued fraction of the inverse Mills ratio
    lambda(alpha) = alpha + 1/(alpha + 2/(alpha + 3/(alpha + ...))).
    Accurate to ~1e-15 for alpha >= 3*sqrt(2); no cancellation for large alpha.

    Parameters
    ----------
    alpha : float or np.array
        Argument of the inverse Mills ratio (scalar or array, evaluated elementwise).
        Should be large and positive (see accuracy above); the continued fraction
        is not meant for small or negative alpha.
    depth : int, optional
        Number of terms of the continued fraction kept (it is truncated at k = depth).
        The default is 60.

    Returns
    -------
    T1 : float or np.array, same shape as alpha
        lambda(alpha) - alpha = 1/(alpha + T2).
    T2 : float or np.array, same shape as alpha
        Tail 2/(alpha + 3/(alpha + ...)) of the continued fraction.
    """

    t = np.zeros_like(alpha)
    for k in range(depth, 1, -1):
        t = k / (alpha + t)
    T2 = t
    T1 = 1.0 / (alpha + T2)
    return T1, T2


def translateMomentsNormalToTruncatedNormalVector(mu_vec: np.ndarray, cov_diag: np.ndarray,
                                                   a: float, b: float, stabilityConstant :float = 3.0) -> tuple[np.ndarray, np.ndarray]:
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

    mu_vec = np.asarray(mu_vec, dtype=float)
    cov_diag = np.asarray(cov_diag, dtype=float)
    sd = np.sqrt(cov_diag)
    alphas = (a - mu_vec) / (np.sqrt(2) * sd)
    betas = (b - mu_vec) / (np.sqrt(2) * sd)

    both_stab = (alphas <= stabilityConstant) & (betas >= -stabilityConstant)
    a_unstab = alphas > stabilityConstant
    b_unstab = betas < -stabilityConstant

    firstMoments = np.empty_like(mu_vec)
    secondMoments = np.empty_like(mu_vec)

    # --- stable branch: unchanged algebra (it is exact) ---
    if np.any(both_stab):
        al, be = alphas[both_stab], betas[both_stab]
        normFactor = np.sqrt(np.pi) * (special.erf(be) - special.erf(al))
        eB = np.exp(-be * be) if np.isfinite(b) else np.zeros_like(be)
        eA = np.exp(-al * al) if np.isfinite(a) else np.zeros_like(al)
        bEB = b * eB if np.isfinite(b) else np.zeros_like(be)
        aEA = a * eA if np.isfinite(a) else np.zeros_like(al)
        phis = np.sqrt(2) * (eB - eA) / normFactor
        kappas = np.sqrt(2) * (bEB - aEA) / normFactor
        m, s = mu_vec[both_stab], sd[both_stab]
        firstMoments[both_stab] = m - s * phis
        secondMoments[both_stab] = s * s + m * firstMoments[both_stab] - s * kappas

    # --- limit branches: one-sided tail, exact to machine precision ---
    # lower tail [a, inf):  E = a + s*T1,  Var = s^2 * T1*(T2 - T1)
    if np.any(a_unstab):
        s = sd[a_unstab]
        T1, T2 = _mills_tails(np.sqrt(2) * alphas[a_unstab])
        E1 = a + s * T1
        firstMoments[a_unstab] = E1
        secondMoments[a_unstab] = E1 * E1 + s * s * T1 * (T2 - T1)
    # upper tail (-inf, b]: mirror x -> -x
    if np.any(b_unstab):
        s = sd[b_unstab]
        T1, T2 = _mills_tails(-np.sqrt(2) * betas[b_unstab])
        E1 = b - s * T1
        firstMoments[b_unstab] = E1
        secondMoments[b_unstab] = E1 * E1 + s * s * T1 * (T2 - T1)
    # NOTE: the tail branches ignore the opposite bound (as the original does);
    # valid when it lies many tail-scales s^2/|bound-mu| away.

    # safety clamp: point mass at the bound -> second moment is bound^2
    lo = firstMoments < a
    firstMoments[lo], secondMoments[lo] = a, a * a
    hi = firstMoments > b
    firstMoments[hi], secondMoments[hi] = b, b * b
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

    # dtype follows mat_in (the values), not index_mat (possibly an integer 0/1 matrix)
    outMat = np.zeros(index_mat.shape, dtype=mat_in.dtype)
    nonZeroRows = np.any(index_mat != 0, axis=1)
    nonZeroCols = np.any(index_mat != 0, axis=0)
    outMat[np.ix_(nonZeroRows,nonZeroCols)] = mat_in
    return outMat

# ---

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


def truncnormSampling(mu: float, sd: float, a: float = 0, b: float = np.inf,
                      rng: np.random.Generator | None = None) -> float:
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
    rng : np.random.Generator or None, optional
        Generator to draw the sample from.
        The default is None (numpy's global RNG).

    Returns
    -------
    sampleTN : double
        sample from scipy's truncnorm tN(mu, sd, [a, b]).
    """

    a,b = calculateBounds(a,b,mu,sd)

    sampleTN = truncnorm.rvs(a,b,mu,sd, random_state=rng)

    return sampleTN

# ---

def precomputeActiveIndexes(index_L: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """
    Precomputes active indexes used for more efficient calculations inside ElasticBilinearModel.

    Parameters
    ----------
    index_L : np.array (p,p)
        square lower diagonal matrix with non-zero diagonal
        (ElasticBilinearModel passes index_L + I).

    Returns
    -------
    active_rows_indexes_with_diag : list
        indexes of active rows + diagonal element.
        The diagonal element comes first: active_rows_indexes_with_diag[col][0] == col.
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
    Distance between intervals <a1, b1> and <a2, b2>.
    For definition see Appendix A of the paper (ElasticGPBilinearModel).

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
    # dtype=float: integer interval bounds would otherwise truncate IoU to 0
    iou_dist = np.zeros(a2.shape, dtype=float)
    euc_dist = np.zeros(a2.shape, dtype=float)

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

    Raises
    ------
    ValueError
        If intervals1 or intervals2 is not of shape (N, 2).

    Returns
    -------
    np.array, (N, M)
        Pairwise interval distance matrix.
    """

    if (intervals1.ndim != 2) or (intervals2.ndim != 2):
        raise ValueError("Intervals array needs to be two-dimensional.")

    if (intervals1.shape[1] != 2) or (intervals2.shape[1] != 2):
        raise ValueError("Intervals array needs to be of shape (N, 2).")

    N1 = intervals1.shape[0]
    N2 = intervals2.shape[0]
    dist_matrix = np.zeros((N1, N2))
    for i in range(N1):
        dist_matrix[i, :] = intDistanceBroad(intervals1[i, 0], intervals1[i, 1], intervals2[:, 0], intervals2[:, 1])

    return dist_matrix


def gradFwd(x: np.ndarray) -> np.ndarray:
    """
    Forward finite-difference operator D (1D, zero boundary).

    Ported from: blinddeconv_mex/@TVOP/private/D.m (1D branch).
    D(x)[i] = x[i+1] - x[i] for i < n-1, D(x)[n-1] = 0.

    Differences are taken along axis 0, so a flat (n,) vector works the same way.

    Parameters
    ----------
    x : np.array, (n,1)
        Column vector to difference (x_hat as stored by the models).

    Returns
    -------
    np.array, (n,1)
        Forward difference of x, same shape as x.
    """

    d = np.empty_like(x)
    d[:-1] = x[1:] - x[:-1]
    d[-1] = 0.0
    return d


def gradAdj(y: np.ndarray) -> np.ndarray:
    """
    Adjoint of gradFwd, D^T.

    Ported from: blinddeconv_mex/@TVOP/private/adjD.m (adjDx branch, column-vector case).
    For n=1, D is the zero operator (gradFwd returns [0]), so D^T y = 0.
    Works along axis 0, so a flat (n,) vector works the same way.

    Parameters
    ----------
    y : np.array, (n,1)
        Column vector to apply the adjoint difference operator to.

    Returns
    -------
    np.array, (n,1)
        D^T y, same shape as y.
    """

    if y.shape[0] == 1:
        return np.zeros_like(y)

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

    Ported from: P.C. Hansen's Regularization Tools.
    DOI: 10.1007/s11075-007-9136-9

    Original: blinddeconv_mex/regu/csvd.m (IMM, 06/22/93) -- reimplemented
    directly via np.linalg.svd's economy-size decomposition rather than porting
    Hansen's m>=n / m<n branching by hand, since full_matrices=False already
    handles both cases.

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

    Ported from: P.C. Hansen's Regularization Tools.
    DOI: 10.1007/s11075-007-9136-9

    Original: blinddeconv_mex/regu/gcvfun.m, the 5-argument (non-dsvd) branch:
    f = lam^2/(s2+lam^2), G = (||f*beta||^2+delta0)/(mn+sum(f))^2.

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

    Ported from: P.C. Hansen's Regularization Tools.
    DOI: 10.1007/s11075-007-9136-9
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

    Ported from: P.C. Hansen's Regularization Tools (via _gcv_curve).
    DOI: 10.1007/s11075-007-9136-9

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
