"""
PAMILT correction model (PAMILTCorrection): kernel/bias-correction part of PAMILT.
Check the class description for more details.
"""

import math
import warnings

import numpy as np
from scipy.stats import chi2

from inversion_toolbox.models.bias_corr.optimisation_bias_corr.optimisation_bilinear import OptimisationBilinear


class PAMILTCorrection(OptimisationBilinear):
    """
    Kernel/bias correction part of PAMILT (Projected Alternating MInimization with
    L1-norm and Total variation regularization).
    Presented at (DOI): https://doi.org/10.1016/j.jhazmat.2022.129806

    For recreating PAMILT, use in tandem with PAMILTSource:
        y_PAMILT, M_PAMILT, scale_factor = data_prep.scaleDataPAMILT(y, M)
        lambda_reg = data_prep.lambdaGCVPAMILT(y_PAMILT, M_PAMILT)
        model_inner = models.optimisation.PAMILTSource(lambda_reg=lambda_reg, iter_count=1, scale_factor=1)
        modelPAMILT = models.bias_corr.PAMILTCorrection(model_inner=model_inner, iter_count=50000, scale_factor=scale_factor)
        modelPAMILT.fit(y_PAMILT, M_PAMILT)
        y_predict = modelPAMILT.predict(M)    # ORIGINAL (unscaled) M

    This class holds the PAMILT equations updating the multiplicative correction h_hat.
    Pass the scaleDataPAMILT factor only here (scale_factor), NOT to the inner model:
    the fit then runs in scaled space and x_hat is rescaled at the end.

    Attributes
    ----------
    x_hat : np.ndarray, (n, 1)
        Point estimate of x in the scaled space, taken from model_inner after each
        outer iteration and not yet divided by scale_factor. getFittedValues() and
        predict() return it in physical units.
    h_hat : np.ndarray, (p, 1)
        Multiplicative correction coefficient of each measurement, y ≈ diag(h_hat) M x,
        rescaled after each step so that its robust center equals center_c.
    M_tilde : np.ndarray, (p, n)
        Corrected SRS matrix, diag(h_hat) M, passed to model_inner.
    history : dict or None
        Per-iteration x_hat in physical units and h_hat, filled by fit() when
        generate_history=True. Read it with getHistory().
    """

    def __init__(self, model_inner,
                 scale_factor: float | None = None,
                 iter_count: int = 50000, reduced_iter_count_IM: int | None = None,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 show_progress: bool = True,
                 center_c: float = 1e-3,
                 step_scale_kernel: float = 1e-3,
                 reduced_warmup_IM: int | None = None,
                 early_stop_flag: bool = True,
                 x_tol: float = 1e-4, kernel_tol: float = 1e-10,
                 x_mean_tol: float = 1e-4, x_mean_window: int = 10) -> None:
        """
        Initialization of the model. Mainly prior/regularization params are saved and
        modifications to fit.

        Parameters
        ----------
        model_inner : OptimisationModelUserInterface
            Model used to update x each outer iteration, e.g. PAMILTSource. Must accept
            fit(y, M, skip_standard_init) and expose getFittedValues() -> (x_hat, *_)
            (a 3-tuple, matching OptimisationModelUserInterface._fitted_values();
            only the first element, x_hat, is used here).
        scale_factor : float or None, optional
            Scaling factor (divisor) of x_hat to obtain x_hat in real physical units.
            This is to be used with when using general_utils.data_prep.scaleDataPAMILT.
            Pass the factor returned by scaleDataPAMILT.
            Or set this to 1.0 to show that no scaling was done
            and that x_hat doesn't need post processing.
            Left at None (the default), a warning is emitted that the model is
            being run on unscaled data.
            Note: passing factor into inner model will cause re-scaling at each step
            which is NOT recommend true PAMILT implementation.
            Handled by OptimisationBilinear.
            The default is None.
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 50000.
        reduced_iter_count_IM : int or None, optional
            None = does no reduction.
            int = sets value of iter_count in model_inner to the value passed (after first iteration).
            The default is None.
        reduced_warmup_IM : int or None, optional
            None = does no reduction (compatible with models without warmup).
            int = sets value of warmup in model_inner to the value passed (after first iteration).
            Set this parameter to non-None value only for Gibbs inner model.
            The default is None.
        generate_history : bool, optional
            Whether or not to track history.
            The default is True.
        flag_check_convergence : bool, optional
            Whether or not to track check convergence.
            The default is True.
        convergence_limit_iter : int, optional
            Number of iterations to check history.
            Does nothing when flag_check_convergence is False.
            Must be at lower or equal than iter_count.
            The default is 20.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is True.
        center_c : float, optional
            Target center of the correction coefficients h_hat after each normalization step.
            In the original article, 1e-3 was chosen empirically.
            The default is 1e-3.
        step_scale_kernel : float, optional
            Scale factor for the gradient-descent step size on h_hat.
            The step is renormalized each iteration by the current gradient's
            magnitude, plus an extra order-of-magnitude snap: step is first computed as
            step_scale_kernel*max(h_hat)/max(|grad|), then rescaled by a power of 10
            so the result always lies in [0.1, 1) - i.e. only the mantissa of
            that quotient (not its order of magnitude) determines the step size
            actually taken.
            The default is 1e-3.
        early_stop_flag : bool, optional
            Whether to stop the outer fit loop early, stops once EITHER:
                - x_hat's relative change between consecutive
                outer iterations drops below x_tol,
                - OR h_hat's drops below kernel_tol,
                - OR the mean of x_hat's relative change over the last
                x_mean_window iterations drops below x_mean_tol.
            Handled by OptimisationBilinear.
            The default is True.
        x_tol : float, optional
            Relative-change tolerance on x_hat used for early stopping.
            Does nothing when early_stop_flag is False.
            The default is 1e-4.
        kernel_tol : float, optional
            Relative-change tolerance on h_hat used for early stopping.
            Does nothing when early_stop_flag is False.
            The default is 1e-10.
        x_mean_tol : float, optional
            Tolerance on the mean relative change of x_hat over the last
            x_mean_window iterations, used for early stopping
            Does nothing when early_stop_flag is False.
            The default is 1e-4.
        x_mean_window : int, optional
            Number of last iterations the mean relative change of x_hat is taken over.
            Does nothing when early_stop_flag is False.
            The default is 10.
        """

        super().__init__(model_inner, scale_factor=scale_factor,
                         iter_count=iter_count, reduced_iter_count_IM=reduced_iter_count_IM,
                         generate_history=generate_history,
                         flag_check_convergence=flag_check_convergence, convergence_limit_iter=convergence_limit_iter,
                         show_progress=show_progress, reduced_warmup_IM=reduced_warmup_IM,
                         early_stop_flag=early_stop_flag,
                         x_tol=x_tol, kernel_tol=kernel_tol,
                         x_mean_tol=x_mean_tol, x_mean_window=x_mean_window)

        self.center_c = center_c

        self._step_scale_kernel = step_scale_kernel


    @staticmethod
    def _unimcd_location(y: np.ndarray, h: int) -> float:
        """
        Robust univariate location estimate (reweighted-MCD mean).

        Parameters
        ----------
        y : np.ndarray, (n,)
            Sample to estimate the location of.
        h : int
            Size of the minimum-variance subset, 1 <= h <= n.

        Returns
        -------
        location : float
            Reweighted-MCD location estimate.

        Notes
        -----
        Raw step (Rousseeuw & Leroy 1987, pp. 171-172): in 1D the MCD h-subset is a contiguous block of the sorted
        data, so the smallest-variance subset is found in O(n log n) by scanning the n-h+1 windows with recursively
        updated sums; on ties the middle window is used (convention).

        Reweighting step (Hubert, Debruyne & Rousseeuw 2018, arXiv:1709.07045): the raw scale is made consistent at
        the normal with c_alpha = alpha / F_{chi2_3}(chi2_{1,alpha}), using alpha = h/n as a finite-sample plug-in
        for the paper's alpha = lim h(n)/n. Points with (y - mu0)^2 / s0^2 <= chi2_{1, 0.975} are kept, and the
        location estimate is their mean.
        """

        y = np.asarray(y, dtype=float).ravel()
        n = y.size
        if n == 0:
            raise ValueError("y must contain at least one observation.")
        if not np.all(np.isfinite(y)):
            raise ValueError("y contains NaN or infinite values.")
        h = int(h)
        if not 1 <= h <= n:
            raise ValueError(f"h must satisfy 1 <= h <= {n}; got {h}.")

        def consistency(alpha):  # alpha / F_{chi2_3}(chi2_{1,alpha})
            if alpha >= 1.0:
                return 1.0
            return alpha / chi2.cdf(chi2.ppf(alpha, df=1), df=3)

        # --- Raw MCD: best contiguous window of the sorted data ----------------
        ys = np.sort(y)
        yc = ys - ys[(n - 1) // 2]                     # centre for numerical stability
        s1 = np.concatenate(([0.0], np.cumsum(yc)))    # window sums via cumulative sums
        s2 = np.concatenate(([0.0], np.cumsum(yc * yc)))
        win_sum = s1[h:] - s1[:-h]
        win_sq = s2[h:] - s2[:-h]
        ss = np.maximum(win_sq - win_sum * win_sum / h, 0.0)

        jmin = int(np.argmin(ss))                      # ties -> middle window (PROGRESS/ROOT)
        tol = 1e-10 * ss[jmin] + 16 * n * np.finfo(float).eps * win_sq[jmin]
        ties = np.flatnonzero(ss <= ss[jmin] + tol)
        j = int(ties[(ties.size - 1) // 2])

        window = ys[j:j + h]
        raw_loc = window.mean()
        raw_scale = math.sqrt(consistency(h / n) * np.mean((window - raw_loc) ** 2))
        if raw_scale == 0.0:                           # exact fit: >= h identical values
            return float(raw_loc)

        # --- Reweighting -------------------------------------------------------
        keep = ((y - raw_loc) / raw_scale) ** 2 <= chi2.ppf(0.975, df=1)
        return float(y[keep].mean())


    def _normalize_kernel(self, kernel: np.ndarray, center: float) -> np.ndarray:
        """
        Robustly rescale the kernel/correction coefficients so that their center
        matches `center`.

        Parameters
        ----------
        kernel : np.ndarray, (p,) or (p,1)
            Kernel/correction coefficients to rescale.
        center : float
            Target center value after rescaling.

        Returns
        -------
        np.ndarray, same shape as kernel
            Rescaled kernel.
        """

        # the location is a statistic of the coefficients, independent of the vector's orientation
        kernel_flat = kernel.reshape(-1)
        kpos = kernel_flat[kernel_flat > 0]

        if kpos.size == 0:
            raise ValueError(
                "_normalize_kernel: kernel has no positive entries to normalize against "
                "(an unstable gradient step likely drove all correction coefficients "
                "non-positive; consider reducing step_scale_kernel)."
            )

        if np.sum(np.abs(np.diff(kernel_flat))) == 0:
            location = 0.5 * np.mean(kpos) + 0.5 * np.median(kpos)
        else:
            q1, q3 = np.percentile(kpos, [25, 75])
            upper_adjacent = q3 + 1.5 * (q3 - q1)
            trimmed = kpos[kpos <= upper_adjacent]
            h = int(np.floor(0.75 * trimmed.shape[0] + 0.5))
            location = self._unimcd_location(trimmed, h)

        return kernel * (1.0 / location) * center


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Init before update. Sets up h_hat (ratio-based initial guess) before optimisation starts.
        h_hat is stored as a column vector (p,1), like the Elastic bias corrections (hh_hat, ...).

        Parameters
        ----------
        y : np.ndarray, (p,)
            vector of measurements.
        M : np.ndarray, (p,n)
            SRS matrix of system.
        """

        super()._init_update(y, M)

        y_flat = self.y.reshape(-1)
        if not np.any(y_flat):
            warnings.warn(
                "y is all zeros: this should not occur in normal use, but an all-zero "
                "measurement vector is degenerate for PAMILT's kernel normalization and "
                "would drive x_hat to a trivial, uninformative all-zero estimate.",
                RuntimeWarning, stacklevel=3,
            )

        with np.errstate(divide="ignore", invalid="ignore"):
            raw_kernel = y_flat / (self.M @ np.ones(self.n))
        raw_kernel = np.nan_to_num(raw_kernel, nan=0.0, posinf=0.0, neginf=0.0)

        # initial normalization targets center=1 (a canonical)
        h0 = self._normalize_kernel(raw_kernel, center=1.0)
        h0[(h0 > 1e6) | (h0 < 1e-2)] = 0.0
        self.h_hat = h0.reshape(-1, 1)

        self.M_tilde = self.h_hat * self.M


    def _fit_bias_corr(self) -> None:
        """
        Gradient step on the kernel/bias correction coefficients h_hat, followed by a
        non-negativity projection and a robust re-normalization, then
        recomputes M_tilde for the next outer iteration.
        """

        # all column vectors: y (p,1), M @ x_hat (p,1), h_hat (p,1)
        Mx = self.M @ self.x_hat
        grad_h = Mx * (Mx * self.h_hat - self.y)

        # Adaptive step: renormalized by gradient magnitude, then snapped into [0.1, 1)
        step = self._step_scale_kernel * np.max(self.h_hat) / max(1e-31, np.max(np.abs(grad_h)))
        order = np.floor(np.log10(step))
        step = step / 10 ** (order + 1)

        self.h_hat = self.h_hat - step * grad_h
        self.h_hat[self.h_hat <= 1e-15] = 0.0
        self.h_hat = np.nan_to_num(self.h_hat, nan=0.0, posinf=0.0, neginf=0.0)
        self.h_hat = self._normalize_kernel(self.h_hat, self.center_c)

        self.M_tilde = self.h_hat * self.M
