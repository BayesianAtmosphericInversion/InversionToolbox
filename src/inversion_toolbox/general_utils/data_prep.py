"""
Data preparation: scaling for the VB, Gibbs and PAMILT models, zero-column handling,
background subtraction and whitening of measurements.
"""

# imports
import numpy as np

from inversion_toolbox.models import model_utils

# ---

def scaleDataVB(y_in: np.ndarray, M_in: np.ndarray, *args: np.ndarray) -> tuple[np.ndarray, ...]:
    """
    Scale data by maximum value of y. Default: y and M.

    Also takes voluntary args which are scaled as well.

    Parameters
    ----------
    y_in : np.array, (p,)
        Measurements to scale.
    M_in : np.array, (p,m)
        SRS matrix to scale.
    *args : np.array
        Additional arrays to scale by the same factor.

    Returns
    -------
    y : np.array, (p,)
        y_in divided by the scaling factor.
    M : np.array, (p,m)
        M_in divided by the scaling factor.
    *args : np.array
        Each additional array passed in, divided by the same factor.
    """

    scalingFactor = np.max(y_in)
    if scalingFactor == 0:
        raise ValueError("y_in passed was full of 0s")

    y = y_in / scalingFactor
    M = M_in / scalingFactor

    # Scale other passed args
    args = list(args)
    for i,arg in enumerate(args):
        args[i] = arg / scalingFactor

    return y, M, *args

def getScalingFactorVB(y_in: np.ndarray) -> float:
    """
    Get the scaling factor of data by maximum value of y.

    Parameters
    ----------
    y_in : np.array, (p,)
        Measurements to compute the scaling factor from.

    Returns
    -------
    scalingFactor : float
        Maximum value of y_in.
    """

    scalingFactor = np.max(y_in)
    if scalingFactor == 0:
        raise ValueError("y_in passed was full of 0s")

    return scalingFactor

# ---

def scaleDataGibbs(y_in: np.ndarray, M_in: np.ndarray, *args: np.ndarray) -> tuple[np.ndarray, ...]:
    """
    Scale data in such a way, that np.dot(col, col) is 1. Default: y and M.

    Parameters
    ----------
    y_in : np.array, (p,)
        Measurements to scale.
    M_in : np.array, (p,m)
        SRS matrix to scale.
    *args : np.array
        Additional arrays to scale by the same factor.

    Returns
    -------
    y : np.array, (p,)
        y_in divided by the scaling factor.
    M : np.array, (p,m)
        M_in divided by the scaling factor.
    *args : np.array
        Each additional array passed in, divided by the same factor.
    """

    scalingFactor = 0

    for col in range(M_in.shape[1]):
        dotProduct = np.dot(M_in[:,col],M_in[:,col])
        scalingFactor = max(scalingFactor, dotProduct)

    if scalingFactor == 0:
        raise ValueError("M_in passed was full of 0s")

    y = y_in / np.sqrt(scalingFactor)
    M = M_in / np.sqrt(scalingFactor)

    # Scale other passed args
    args = list(args)
    for i,arg in enumerate(args):
        args[i] = arg / np.sqrt(scalingFactor)
    
    return y, M, *args


def getScalingFactorGibbs(y_in: np.ndarray, M_in: np.ndarray) -> float:
    """
    Get the scaling factor of data in such a way, that np.dot(col, col) is 1.

    Parameters
    ----------
    y_in : np.array, (p,)
        Unused -- kept for signature symmetry with scaleDataGibbs.
    M_in : np.array, (p,m)
        SRS matrix the scaling factor is computed from.

    Returns
    -------
    scalingFactor : float
        sqrt of the largest np.dot(col, col) across M_in's columns.
    """

    scalingFactor = 0

    for col in range(M_in.shape[1]):
        dotProduct = np.dot(M_in[:,col],M_in[:,col])
        scalingFactor = max(scalingFactor, dotProduct)

    if scalingFactor == 0:
        raise ValueError("M_in passed was full of 0s")

    return np.sqrt(scalingFactor)

# ---

def dropZeroColumns(M_in: np.ndarray, *args: np.ndarray) -> tuple[np.ndarray, ...]:
    """
    Identify and drop all-zero columns of M_in (source-grid cells with zero
    sensitivity across every measurement - unidentifiable from the data, and
    a known cause of Gibbs-sampling collapse).

    Parameters
    ----------
    M_in : np.array, (p,m)
        SRS matrix whose all-zero columns should be dropped.
    *args : np.array, (p,m)
        Additional matrices sharing M_in's column layout (e.g. Mh, Mv, Mt for
        the Elastic bilinear family) to drop the same columns from.

    Raises
    ------
    ValueError
        If M_in has no non-zero columns at all.

    Returns
    -------
    M : np.array, (p,k)
        M_in with its all-zero columns removed.
    cols_keep : np.array, (k,)
        Indices (into the original m columns) of the columns that were kept --
        pass this to restoreZeroColumns() to map a fitted result back to the
        original, untrimmed width.
    *args : np.array, (p,k)
        Each additional matrix passed in, with the same columns dropped.
    """

    cols_keep = np.array([col for col in range(M_in.shape[1])
                           if np.dot(M_in[:, col], M_in[:, col]) > 0])

    if cols_keep.size == 0:
        raise ValueError("M_in passed had no non-zero columns")

    M = M_in[:, cols_keep]
    trimmed_args = tuple(arg[:, cols_keep] for arg in args)

    return (M, cols_keep) + trimmed_args


def restoreZeroColumns(fitted: np.ndarray, cols_keep: np.ndarray, m_full: int) -> np.ndarray:
    """
    Undo dropZeroColumns() on a fitted result: map a vector or covariance
    matrix computed on the trimmed k columns back to the original m-wide
    layout, filling the dropped (all-zero, unidentifiable) columns with 0 --
    the same padding GibbsLinearBayesian's old skip_zero_columns=True used to
    do internally in _fitted_values() (see dropZeroColumns()).

    Parameters
    ----------
    fitted : np.array, (k,) or (k,k)
        A fitted quantity computed on dropZeroColumns()'s trimmed output (e.g.
        x_hat, or sigma_x_hat/xxT_hat). 1D is treated as a mean-like vector,
        2D as a covariance-like matrix.
    cols_keep : np.array, (k,)
        Indices returned by dropZeroColumns(), identifying which of the
        original m columns these k entries/rows correspond to.
    m_full : int
        Width to restore to (M_in.shape[1] from the original,
        pre-dropZeroColumns() matrix).

    Raises
    ------
    ValueError
        If fitted is neither 1D nor 2D.

    Returns
    -------
    np.array, (m_full,) or (m_full, m_full)
        fitted re-inflated to width m_full, with 0s at the dropped columns
        (and, for the 2D case, 0s at every row/col touching a dropped column).
    """

    if fitted.ndim == 1:
        full = np.zeros(m_full)
        full[cols_keep] = fitted
    elif fitted.ndim == 2:
        full = np.zeros((m_full, m_full))
        full[np.ix_(cols_keep, cols_keep)] = fitted
    else:
        raise ValueError(f"fitted must be 1D or 2D, got {fitted.ndim}D")

    return full

# ---

def scaleDataPAMILT(y_in: np.ndarray, M_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Scale the measurements y and the SRS matrix M for use with PAMILTSource.

    Two steps (the scaling used by the original MATLAB PAMILT): y_in and M_in are divided
    by yScaleFactor = max|y_in| (unlike scaleDataVB, which uses max(y_in)), then M is
    divided by its own maximum absolute value xScaleFactor:

        y = y_in / yScaleFactor
        M = M_in / (yScaleFactor * xScaleFactor)

    The first step keeps x unchanged (y = Mx still holds); the second makes the largest
    absolute entry of M equal to 1 (the fitted x is then xScaleFactor * x),
    which PAMILTSource's lambda_reg/step defaults are calibrated for. Real dispersion
    matrices can have entries many orders of magnitude below 1, which silently starves
    the data-fit gradient relative to the fixed-weight L1/TV regularization terms.

    Pass xScaleFactor to PAMILTSource / PAMILTCorrection (scale_factor=...), which
    uses it to map the fitted x back to the original units.

    Parameters
    ----------
    y_in : np.array, (p,)
        Measurements to scale.
    M_in : np.array, (p,m)
        SRS matrix to scale.

    Returns
    -------
    y : np.array, (p,)
        y_in divided by yScaleFactor.
    M : np.array, (p,m)
        M_in divided by yScaleFactor and then by its own maximum absolute value.
    xScaleFactor : float
        Divisor applied to M in the second step, i.e. max(|M_in / yScaleFactor|).
        Pass this to PAMILTSource(scale_factor=...).
    """

    yScaleFactor, xScaleFactor = getScalingFactorPAMILT(y_in, M_in)
    y = y_in / yScaleFactor
    M = M_in / (yScaleFactor * xScaleFactor)

    return y, M, xScaleFactor


def getScalingFactorPAMILT(y_in: np.ndarray, M_in: np.ndarray) -> tuple[float, float]:
    """
    Scaling factors used by scaleDataPAMILT.

    Parameters
    ----------
    y_in : np.array, (p,)
        Measurements.
    M_in : np.array, (p,m)
        SRS matrix.

    Returns
    -------
    yScaleFactor : float
        Maximum absolute value of y_in.
    xScaleFactor : float
        Maximum absolute value of M_in / yScaleFactor.
    """

    yScaleFactor = np.max(np.abs(y_in))
    if yScaleFactor == 0:
        raise ValueError("y_in passed was full of 0s")
    xScaleFactor = np.max(np.abs(M_in / yScaleFactor))

    return yScaleFactor, xScaleFactor


def lambdaGCVPAMILT(y_in: np.ndarray, M_in: np.ndarray) -> float:
    """
    Select lambda_reg for PAMILT via Generalized Cross-Validation on (M_in, y_in).

    Thin wrapper around models.model_utils.csvd + models.model_utils.gcv, exposed
    here so a lambda_reg can be pre-selected explicitly.
    Useful when PAMILTSource is used as the inner model for PAMILTCorrection.
    This allows for an honest 1:1 re-creation of PAMILT.

    Parameters
    ----------
    y_in : np.array, (p,)
        Measurements (e.g. y_PAMILT, or y as passed to PAMILTCorrection.fit()).
    M_in : np.array, (p,m)
        SRS matrix to select lambda_reg on (e.g. M_PAMILT, the plain matrix --
        not a kernel-corrected M_tilde).

    Returns
    -------
    lambda_reg : float
        GCV-selected regularization parameter.
    """

    U, s = model_utils.csvd(M_in)
    lambda_reg = model_utils.gcv(U, s, y_in.reshape(-1))

    return lambda_reg


def subtractBackgroundMeasurements(y_in: np.ndarray, y_bg: np.ndarray) -> np.ndarray:
    """
    Subtract background y_bg from measurements y_in.
    Note: it is best done as the first thing before scaling y_in.

    Parameters
    ----------
    y_in : np.array, (p,)
        Measurements with background.
    y_bg : np.array, (p,)
        Background of measurements y_in.

    Returns
    -------
    y : np.array, (p,)
        y_in with y_bg subtracted (y_in - y_bg).
    """

    return y_in - y_bg


def whiteningMeasurementsObservationErr(y_in: np.ndarray, M_in: np.ndarray,
                                         R_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Whitening utilizing observation-error covariance matrix R_obs.
    Whitening is applied to y_in and M_in to ensure x_hat has the same scale.

    Parameters
    ----------
    y_in : np.array, (p,)
        Measurements to whiten.
    M_in : np.array, (p,m)
        SRS matrix to whiten.
    R_obs : np.array, (p,p)
        Observation-error covariance matrix.

    Returns
    -------
    y : np.array, (p,)
        y_in whitened via R_obs.
    M : np.array, (p,m)
        M_in whitened via R_obs.
    """

    L_obs = np.linalg.cholesky(R_obs)
    R_scale = np.linalg.inv(L_obs)
    y = R_scale @ y_in
    M = R_scale @ M_in

    return y, M
