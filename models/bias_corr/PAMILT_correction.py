import warnings
from collections import deque
from typing import Self

import numpy as np
from scipy.stats import chi2
from tqdm import tqdm

from models.GeneralModel import ConvergenceWarning
from models.bias_corr.GeneralBilinearModel import BilinearModelUserInterface


class PAMILT_correction(BilinearModelUserInterface):
    """
    Kernel/bias correction part of PAMILT (Projected Alternating MInimization with
    L1-norm and Total variation regularization).
    Presented at (DOI): https://doi.org/10.1016/j.jhazmat.2022.129806

    For recreating PAMILT, use in tandem with PAMILT_source:
        M_PAMILT, scale_factor = dataPrep.scalePAMILT(M)
        lambda_reg = dataPrep.lambdaGCVPAMILT(y, M_PAMILT)
        model_inner = models.optimization.PAMILT_source(lambda_reg=lambda_reg, iter_count=1,
                                                       scale_factor=1)
        modelPAMILT = models.bias_corr.PAMILT_correction(model_inner=model_inner, iter_count=50000,
                                                        scale_factor=scale_factor)

    The scalePAMILT factor goes to PAMILT_correction (via scale_factor).
    Do NOT pass it to the inner model model.
    The inner model runs entirely in scaled space.
    Passing it into this function, it only rescales at the very end.
    """

    def __init__(self, model_inner,
                 scale_factor: float = None,
                 iter_count: int = 50000, reduced_iter_count_IM: int | None = None,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 show_progress: bool = False,
                 center_c: float = 1e-3, kernel_regu: float = 0.0,
                 adaptive_step: bool = True,
                 step_scale_kernel: float = 1e-3,
                 reduced_warmup_IM: int | None = None,
                 early_stop_flag: bool = False,
                 x_tol: float = 1e-4, kernel_tol: float = 1e-10,
                 x_mean_tol: float = 1e-4, x_mean_window: int = 10) -> None:
        """
        Initialization of the model. Mainly prior/regularization params are saved and
        modifications to fit.

        Parameters
        ----------
        model_inner : an x-only optimization model, e.g. PAMILT_source
            Model used to update x each outer iteration. Must accept
            fit(y, M, skip_standard_init) and expose getFittedValues() -> (x_hat, *_)
            (a 3-tuple, matching OptimizationModelUserInterface._fittedValues();
            only the first element, x_hat, is used here).
        scale_factor : float, optional
            Scaling factor (divisor) of x_hat to obtain x_hat in real physical units.
            This is to be used with when using general_utils.dataPrep.scalePAMILT.
            Pass the factor returned by scalePAMILT.
            Or set this to 1.0 to show that no scaling was done
            and that x_hat doesn't need post processing.
            Left at None (the default), a warning is emitted that PAMILT_source is
            being run on unscaled data.
            Note: passing factor into inner model will cause re-scaling at each step
            which is NOT recommend true PAMILT implementation.
            The default is None.
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 50000.
        reduced_iter_count_IM : None/int, optional
            None = does no reduction.
            int = sets value of iter_count in model_inner to the value passed (after first iteration).
            The default is None.
        reduced_warmup_IM : None/int, optional
            None = does no reduction (compatible with models without warmup).
            int = sets value of warmup in model_inner to the value passed (after first iteration).
            Set this parameter to non-None value only for Gibbs inner model.
            The default is None.
        generate_history : bool, optional
            Whether or not to track history.
            The default is True.
        flag_check_convergence: bool, optional
            Whether or not to track check convergence.
            The default is True.
        convergence_limit_iter: int, optional
            Number of iterations to check history.
            Does nothing when flag_check_convergence is False.
            Must be at lower or equal than iter_count.
            The default is 20.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is False.
        center_c : float, optional
            Target center of the correction coefficients h_hat after each normalization step.
            In the original article, 1e-3 was chosen empirically.
            The default is 1e-3.
        kernel_regu : float, optional
            Optional Tikhonov weight on the kernel/correction-coefficient gradient
            The default is 0.0.
        adaptive_step : bool, optional
            Whether the gradient-descent step size on h_hat is renormalized each
            iteration by the current gradient's magnitude, plus an extra
            order-of-magnitude snap: step is first computed as
            step_scale_kernel*max(k)/max(|grad|), then rescaled by a power of 10
            so the result always lies in [0.1, 1) - i.e. only the mantissa of
            that quotient (not its order of magnitude) determines the step size
            actually taken.
            If False, a fixed step size (step_scale_kernel, used directly) is
            taken every iteration instead.
            The default is True.
        step_scale_kernel : float, optional
            Scale factor for the gradient-descent step size on h_hat.
            The default is 1e-3.
        early_stop_flag : bool, optional
            Whether to stop the outer fit loop early, following the original MATLAB
            implementation: stops once EITHER x_hat's relative change between
            consecutive outer iterations drops below x_tol, OR h_hat's drops below
            kernel_tol, OR the mean of x_hat's relative change over the last
            x_mean_window iterations drops below x_mean_tol.
            The default is False.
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
            (udiff10tol in the original MATLAB implementation).
            Does nothing when early_stop_flag is False.
            The default is 1e-4.
        x_mean_window : int, optional
            Number of last iterations the mean relative change of x_hat is taken over.
            Does nothing when early_stop_flag is False.
            The default is 10.
        """

        super().__init__(model_inner, iter_count=iter_count, reduced_iter_count_IM=reduced_iter_count_IM,
                         generate_history=generate_history,
                         flag_check_convergence=flag_check_convergence, convergence_limit_iter=convergence_limit_iter,
                         show_progress=show_progress, reduced_warmup_IM=reduced_warmup_IM)

        if scale_factor is None:
            scale_factor = 1
            warnings.warn(
                "PAMILT_correction is being ran on unscaled data (scale factor is left on "
                "default 1.0) - PAMILT works better with scaled data",
                stacklevel=2,
            )

        if not scale_factor > 0:
            raise ValueError(f"scale_factor must be > 0, got {scale_factor}.")
        self.scale_factor = scale_factor

        self.center_c = center_c
        self.kernel_regu = kernel_regu

        self._adaptive_step = adaptive_step
        self._step_scale_kernel = step_scale_kernel

        self._early_stop_flag = early_stop_flag
        self._x_tol = x_tol
        self._kernel_tol = kernel_tol
        self._x_mean_tol = x_mean_tol
        self._x_mean_window = x_mean_window

        self.h_hat = None

        self._allowed_deviance_norm_x = 0.01
        self._convergence_x_prev = None
        self._convergence_x_movement = 0.0
        self._convergence_h_prev = None
        self._convergence_h_movement = 0.0


    @staticmethod
    def _unimcdLocation(y: np.ndarray, h: int) -> float:
        """
        Robust univariate location estimate (reweighted-MCD mean).

        Parameters
        ----------
        y : np.array, (n,)
            Sample to estimate the location of.
        h : int
            Size of the minimum-variance subset, 1 <= h <= n.

        Returns
        -------
        location : float
            Reweighted-MCD location estimate.
        """
        # Raw step (Rousseeuw & Leroy 1987, pp. 171-172): in one dimension the MCD
        # h-subset is a contiguous block of the sorted data, so the subset with the
        # smallest variance is found in O(n log n) by sorting and scanning the n-h+1
        # windows with recursively updated sums.
        #
        # Reweighting step (Hubert, Debruyne & Rousseeuw 2018, arXiv:1709.07045):
        # the raw scale is made consistent at the normal with
        # c_alpha = alpha / F_{chi2_3}(chi2_{1,alpha}), where the paper defines
        # alpha = lim h(n)/n; here alpha = h/n is used as a finite-sample plug-in.
        # Points with (y - mu0)^2 / s0^2 <= chi2_{1, 0.975} are kept, and the
        # location estimate is their mean.
        #
        # Note: on ties we use middle-window (convention)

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


    def _normalizeKernel(self, kernel: np.ndarray, center: float) -> np.ndarray:
        """
        Robustly rescale the kernel/correction coefficients so that their center
        matches `center`.

        Parameters
        ----------
        kernel : np.array, (p,)
            Kernel/correction coefficients to rescale.
        center : float
            Target center value after rescaling.

        Returns
        -------
        np.array, (p,)
            Rescaled kernel.
        """

        kpos = kernel[kernel > 0]

        if kpos.size == 0:
            raise ValueError(
                "_normalizeKernel: kernel has no positive entries to normalize against "
                "(an unstable gradient step likely drove all correction coefficients "
                "non-positive; consider reducing step_scale_kernel)."
            )

        if np.sum(np.abs(np.diff(kernel))) == 0:
            location = 0.5 * np.mean(kpos) + 0.5 * np.median(kpos)
        else:
            q1, q3 = np.percentile(kpos, [25, 75])
            upper_adjacent = q3 + 1.5 * (q3 - q1)
            trimmed = kpos[kpos <= upper_adjacent]
            h = int(np.floor(0.75 * trimmed.shape[0] + 0.5))
            location = self._unimcdLocation(trimmed, h)

        return kernel * (1.0 / location) * center


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Init before update. Sets up h_hat (ratio-based initial guess) before optimization starts.

        Parameters
        ----------
        y : np.array, (p,)
            vector of measurements.
        M : np.array, (p,n)
            SRS matrix of system.
        """

        super()._init_update(y, M)

        self.x_hat = None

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
        h0 = self._normalizeKernel(raw_kernel, center=1.0)
        h0[(h0 > 1e6) | (h0 < 1e-2)] = 0.0
        self.h_hat = h0

        self.M_tilde = self.h_hat.reshape(-1, 1) * self.M


    def _fitBiasCorr(self) -> None:
        """
        Gradient step on the kernel/bias correction coefficients h_hat, followed by a
        non-negativity projection and a robust re-normalization, then
        recomputes M_tilde for the next outer iteration.
        """

        y_flat = self.y.reshape(-1)
        Mx = self.M @ self.x_hat
        grad_k = Mx * (Mx * self.h_hat - y_flat)
        if self.kernel_regu:
            grad_k = grad_k + self.kernel_regu * self.h_hat * 2

        if self._adaptive_step:
            step = self._step_scale_kernel * np.max(self.h_hat) / max(1e-31, np.max(np.abs(grad_k)))
            order = np.floor(np.log10(step))
            step = step / 10 ** (order + 1)
        else:
            step = self._step_scale_kernel

        self.h_hat = self.h_hat - step * grad_k
        self.h_hat[self.h_hat <= 1e-15] = 0.0
        self.h_hat = np.nan_to_num(self.h_hat, nan=0.0, posinf=0.0, neginf=0.0)
        self.h_hat = self._normalizeKernel(self.h_hat, self.center_c)

        self.M_tilde = self.h_hat.reshape(-1, 1) * self.M


    def fit(self, y: np.ndarray, M: np.ndarray) -> Self:
        """
        Fits model_inner (the x-update) and the kernel/correction coefficients
        h_hat in alternation (PAMILT correction).
        This class also provides option for early stopping when early_stop_flag=True.

        Parameters
        ----------
        y : np.array, (p,)
            measurements, assumed: y = W*M*x + epsilon.
        M : np.array, (p,n)
            SRS matrix (matrix of linear system).
        """

        self._init_update(y, M)

        if self._flag_check_convergence:
            self._reset_convergence_state()

        if self._generate_history:
            self._init_history()

        skip_init = False
        stopped_early = False
        x_rel_change_window = deque(maxlen=self._x_mean_window)

        for iter_i in tqdm(range(self._iter_count), disable=not self._show_progress, desc="Bias correction fit"):
            x_prev, h_prev = self.x_hat, self.h_hat

            self.model_inner = self.model_inner.fit(y.reshape(-1), self.M_tilde, skip_standard_init=skip_init)
            self.x_hat, _, _ = self.model_inner.getFittedValues()

            if self._reduced_iter_count is not None:
                self.model_inner._iter_count = self._reduced_iter_count

            if self._reduced_warmup_IM is not None:
                self.model_inner.warmup = self._reduced_warmup_IM

            self._fitBiasCorr()

            skip_init = True

            if self._flag_check_convergence:
                if iter_i >= self._iter_count - self._iter_check_history:
                    self._convergence_hist()

            if self._generate_history:
                self._update_history()

            if self._early_stop_flag and iter_i > 1:
                x_rel_change = np.linalg.norm(self.x_hat - x_prev) / np.linalg.norm(x_prev)
                h_rel_change = np.linalg.norm(self.h_hat - h_prev) / np.linalg.norm(h_prev)
                # early stop if either converges (as in the original MATLAB implementation)
                if x_rel_change <= self._x_tol or h_rel_change <= self._kernel_tol:
                    stopped_early = True
                    break
                # early stop if x_hat's mean relative change over the last window is small
                x_rel_change_window.append(x_rel_change)
                if len(x_rel_change_window) == self._x_mean_window and np.mean(x_rel_change_window) <= self._x_mean_tol:
                    stopped_early = True
                    break

        if self._generate_history:
            self._history = self.history
        self._fitted = True

        if self._flag_check_convergence:
            if self._iter_count >= self._iter_check_history and not stopped_early:
                self._convergence_check()
            else:
                # Either iter_count was too small to fill the check window, or
                # early_stop_flag broke out of the loop before it filled: skip rather
                # than compare against a not-fully-populated window.
                warnings.simplefilter("always", ConvergenceWarning)
                warnings.warn(
                    f"Skipping convergence check: the last {self._iter_check_history} "
                    f"(convergence_limit_iter) of {self._iter_count} iterations did not all run "
                    "this fit() call (iter_count too small, or early_stop_flag broke out of the loop early).",
                    ConvergenceWarning, stacklevel=2,
                )

        return self


    def _fittedValues(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Getter for fitted values: x_hat, h_hat.

        x_hat is divided by self.scale_factor first so the released-mass estimate
        is reported in physical units (see scale_factor in __init__); with the
        default scale_factor=1.0 this is a no-op and x_hat stays in scaled space.

        Returns
        -------
        x_hat : np.array, (n,)
            Estimated release profile (point estimate), the scaled-space iterate
            divided by scale_factor.
        h_hat : np.array, (p,)
            Estimated correction coefficients (diag(W) in the article).
        """

        return self.x_hat / self.scale_factor, self.h_hat


    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Predict y using the fitted point estimate of x_hat and the fitted
        correction coefficients h_hat (article Eq. 14: W @ M @ x, the corrected
        simulation), mirroring BayesianBilinearModelUserInterface.predict()'s
        Mtilde @ mu_x pattern.

        Note: h_hat is a per-measurement correction, so M must match the
        measurement set (row count/order) the model was fitted on.

        Parameters
        ----------
        M : np.array, (p, n)
            SRS matrix to predict upon.
            Matrix must match shape with fitted M.

        Returns
        -------
        y_hat : np.array, (p,)
            Prediction of y.
        """

        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        corrected_M = self.h_hat.reshape(-1, 1) * M
        return corrected_M @ self.x_hat


    def _reset_convergence_state(self) -> None:
        """
        Reset convergence-tracking state so that a fit() call is judged only on its own
        iteration history, not on leftover values from a previous fit() call on this instance.
        """

        super()._reset_convergence_state()
        self._convergence_x_prev = None
        self._convergence_x_movement = 0.0
        self._convergence_h_prev = None
        self._convergence_h_movement = 0.0


    def _convergence_hist(self) -> None:
        """
        Historization for convergence.

        Accumulates the L1 movement of x_hat and h_hat between consecutive
        iterations of the check window, instead of storing every snapshot.
        """

        self._iter_convergence = (self._iter_convergence + 1) % self._iter_check_history

        x_now = self.x_hat.reshape(-1)
        if self._convergence_x_prev is not None:
            self._convergence_x_movement += np.linalg.norm(x_now - self._convergence_x_prev, 1)
        self._convergence_x_prev = x_now.copy()

        h_now = self.h_hat.reshape(-1)
        if self._convergence_h_prev is not None:
            self._convergence_h_movement += np.linalg.norm(h_now - self._convergence_h_prev, 1)
        self._convergence_h_prev = h_now.copy()


    def _convergence_check(self) -> None:
        """
        Check of convergence based on the cumulative movement of x_hat and h_hat
        across the check window, relative to their final (most recent) value.
        """

        converged_x = self._convergence_x_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_x_prev, 1)
        converged_h = self._convergence_h_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_h_prev, 1)

        # To force visibilty of warning
        warnings.simplefilter("always", ConvergenceWarning)

        if not converged_x:
            warnings.warn("Not converged on sum of elements of x_hat. " "(Difference larger than 1%.)", ConvergenceWarning, stacklevel=3)
        if not converged_h:
            warnings.warn("Not converged on sum of elements of h_hat. " "(Difference larger than 1%.)", ConvergenceWarning, stacklevel=3)


    def _init_history(self) -> None:
        """
        Init tracking of history for the model.
        """

        self.history = {"x_hat": [], "h_hat": []}


    def _update_history(self) -> None:
        """
        Update history.

        x_hat is stored divided by self.scale_factor so getHistory()["x_hat"] is
        on the same (physical) scale as getFittedValues(); with the default
        scale_factor=1.0 this matches the base behaviour.
        """

        self.history["x_hat"].append(self.x_hat / self.scale_factor)
        self.history["h_hat"].append(self.h_hat.copy())
