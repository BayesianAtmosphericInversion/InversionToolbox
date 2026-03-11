# imports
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
    b_wrong = firstMoments > b
    if b_wrong.size > 0:
        firstMoments[b_wrong] = b
        secondMoments[b_wrong] = np.abs(b)
    
    # Correct a outside of bounds
    a_wrong = firstMoments < a
    if a_wrong.size > 0:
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


# TODO ODSTRANIT - nebude použito
def padTopLeft(matIn, shapeToPadTo):
    """
    Pads matrix to be surronded by zeros from top-left.
    Matrix is, as a result, in the bot-right.

    Parameters
    ----------
    matIn : np.array, (m,m)
        matrix to be padded.
    shapeToPadTo : int
        shape of resulting square matrix.

    Returns
    -------
    newMat : np.array, (shapeToPadTo,shapeToPadTo)
        matrix with the matIn in the bot-right corner, padded with zeros.
    """
    
    startInd = matIn.shape[0]
    newMat = np.zeros((shapeToPadTo,shapeToPadTo))
    newMat[-startInd:,-startInd:] = matIn
    return newMat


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

