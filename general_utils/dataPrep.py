# imports
import numpy as np

import models.modelUtils as modelUtils

# ---

def scaleData(y_in: np.ndarray, M_in: np.ndarray, *args: np.ndarray) -> tuple[np.ndarray, ...]:
    """
    Scale data by maximum value of y. Default: y and M.
    
    Also takes voluntary args which are scaled as well. 
    """
    
    scalingFactor = np.max(y_in)
    
    y = y_in / scalingFactor
    M = M_in / scalingFactor
    
    # Scale other passed args
    args = list(args)
    for i in range(len(args)):
        args[i] = args[i] / scalingFactor
    
    return y, M, *args

def get_scalingFactor(y_in: np.ndarray) -> float:
    """
    Scale data by maximum value of y. Default: y and M.
    
    Also takes voluntary args which are scaled as well. 
    """
    
    scalingFactor = np.max(y_in)
    
    return scalingFactor

# ---

def scalarRescaleDataGibbs(y_in: np.ndarray, M_in: np.ndarray, *args: np.ndarray) -> tuple[np.ndarray, ...]:
    """
    Scale data in such a way, that np.dot(col, col) is 1. Default: y and M.
    
    Also takes voluntary args which are scaled as well. 
    """
    
    scalingFactor = 0
    
    for col in range(M_in.shape[1]):
        dotProduct = np.dot(M_in[:,col],M_in[:,col])
        if scalingFactor < dotProduct:
            scalingFactor = dotProduct
    
    if scalingFactor == 0:
        raise ValueError("M_in passed was full of 0s")
    
    y = y_in / scalingFactor
    M = M_in / scalingFactor
    
    # Scale other passed args
    args = list(args)
    for i in range(len(args)):
        args[i] = args[i] / scalingFactor
    
    return y, M, *args


def get_Gibbs_scalingFactor(y_in: np.ndarray, M_in: np.ndarray) -> float:
    """
    Scale data in such a way, that np.dot(col, col) is 1. Default: y and M.

    Also takes voluntary args which are scaled as well.
    """

    scalingFactor = 0

    for col in range(M_in.shape[1]):
        dotProduct = np.dot(M_in[:,col],M_in[:,col])
        if scalingFactor < dotProduct:
            scalingFactor = dotProduct

    if scalingFactor == 0:
        raise ValueError("M_in passed was full of 0s")

    return scalingFactor

# ---

def scalePAMILT(y_in: np.ndarray, M_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Scale both y and M by M's own maximum absolute value. For use with PAMILT, whose
    lambda_tv/center_c defaults are calibrated against an M with max entry ~1
    (matching the MATLAB reference's lbfgsscale preprocessing:
    ETEX_PAMILT_clean.m, lbfgsscale = 1/max(sanmen2dsys(:)); A =
    W*sanmen2dsys*lbfgsscale). Real dispersion matrices can otherwise have entries
    many orders of magnitude below 1, which silently starves the data-fit gradient
    relative to the regularization terms.

    Unlike scaleData, the scaling factor is derived from M's own magnitude, not
    max(y). But like scaleData, y and M are divided by the SAME factor here, so a
    fitted x_hat comes back directly in original units: for any scalar k, dividing
    both sides of y = W@M@x by k leaves x unchanged (y/k = W@(M/k)@x), so no
    un-scaling step is needed on the result -- unlike an M-only scaling, which
    would require dividing the fitted x_hat back by the same factor.

    Parameters
    ----------
    y_in : np.array, (p,)
        Measurements to scale.
    M_in : np.array, (p,m)
        SRS matrix to scale.

    Returns
    -------
    y : np.array, (p,)
        y_in divided by the maximum absolute value of M_in.
    M : np.array, (p,m)
        M_in divided by its own maximum absolute value.
    """

    scalingFactor = get_PAMILT_scalingFactor(M_in)

    y = y_in / scalingFactor
    M = M_in / scalingFactor

    return y, M


def get_PAMILT_scalingFactor(M_in: np.ndarray) -> float:
    """
    Scaling factor used by scalePAMILT: the maximum absolute value of M_in.

    Parameters
    ----------
    M_in : np.array, (p,m)
        SRS matrix.

    Returns
    -------
    scalingFactor : float
        Maximum absolute value of M_in.
    """

    scalingFactor = np.max(np.abs(M_in))

    return scalingFactor


def GCV_lambda_PAMILT(y_in: np.ndarray, M_in: np.ndarray) -> float:
    """
    Select lambda_tv for PAMILT via Generalized Cross-Validation on (M_in, y_in).

    Thin wrapper around models.modelUtils.csvd + models.modelUtils.gcv, exposed
    here so a lambda_tv can be pre-selected explicitly -- e.g. on the plain,
    pre-correction M_PAMILT -- and passed to LassoTV_x(lambda_tv=...) before
    wrapping it in PAMILT_correction. See PAMILT_correction's docstring
    ("Deviations from the MATLAB reference") for why this matters: left at its
    default of None, LassoTV_x would instead auto-select lambda_tv on
    PAMILT_correction's kernel-corrected M_tilde, which does not match
    ETEX_PAMILT_clean.m's lambda_TV selection (computed once, on the plain
    system matrix, before the kernel is even estimated).

    Parameters
    ----------
    y_in : np.array, (p,)
        Measurements (e.g. y_PAMILT, or y as passed to PAMILT_correction.fit()).
    M_in : np.array, (p,m)
        SRS matrix to select lambda_tv on (e.g. M_PAMILT, the plain matrix --
        not a kernel-corrected M_tilde).

    Returns
    -------
    lambda_tv : float
        GCV-selected regularization parameter.
    """

    U, s = modelUtils.csvd(M_in)
    lambda_tv = modelUtils.gcv(U, s, y_in.reshape(-1))

    return lambda_tv
