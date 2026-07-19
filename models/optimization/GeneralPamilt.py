from typing import Self

import numpy as np
from scipy.stats import chi2
from tqdm import tqdm

from models.GeneralDeconvModel import OptimizationModelUserInterface


class GeneralPamilt(OptimizationModelUserInterface):
    """
    General base for PAMILT-family point-estimate blind-deconvolution models.

    Reference: Fang, S., Dong, X., Zhuang, S., Tian, Z., Chai, T., Xu, Y., Zhao, Y.,
    Sheng, L., Ye, X., Xiong, W. (2022), "Oscillation-free source term inversion of
    atmospheric radionuclide releases with joint model bias corrections and
    non-smooth competing priors", J. Hazard. Mater. 440, 129806.
    https://doi.org/10.1016/j.jhazmat.2022.129806
    (see corrigendum https://doi.org/10.1016/j.jhazmat.2022.130611 for the Eq. 7-8 fix
    this implementation already follows: the update uses elementwise sign(.), not a
    global-L2-norm-normalized gradient)

    Ported from: blinddeconv_mex/ETEX_PAMILT_clean.m ->
    projected_am/blind_pam_test_dxw_v6.m, cross-checked against the article above.

    Jointly estimates the release profile x_hat (sigma in the article) and a diagonal
    per-measurement correction/kernel term k_hat (diag(W) in the article) by
    alternating a source-update step (deferred to subclasses, see _update_x) with a
    gradient + projection + robust-renormalization step on k_hat (article Eq. 8-9).
    Concrete subclasses differ only in the regularization applied to the x-update --
    see PamiltLassoTV (the article's actual proposed method, combined L1+TV),
    PamiltLasso, PamiltAnisoTV, PamiltNoRegu and PamiltTikhonov (the other branches
    of blind_pam_test_dxw_v6.m's finallossfunc switch, lines 54-110). Everything
    else below -- kernel handling, initialization, convergence checking, prediction
    and history tracking -- is shared by all of them and ported from the structure
    common to every finallossfunc branch.

    This is a point-estimate (non-Bayesian) model: _fittedValues() returns (x_hat,
    k_hat) only, with no covariance or noise-precision estimate.

    Deviations from the MATLAB reference (blind_pam_test_dxw_v6.m)
    -----------------------------------------------------------------
    - lambda_tv is a required input, not auto-selected via GCV. The MATLAB script
      picks lambda_TV once via Hansen's csvd/gcv on the unweighted Tikhonov problem
      (ETEX_PAMILT_clean.m lines 60-62) before calling the solver; that selection step
      is not implemented here (still open, per the article's Section 3.2.3 / Fig. 8).
    - the undocumented third stopping criterion (a 10-iteration moving average of the
      x relative change, 'udiff_10' in blind_pam_test_dxw_v6.m lines 241-260) is not
      replicated -- only the two-condition stopping rule from the article's Table 1 is
      used (relative change of x_hat OR k_hat below tolerance).
    - the kernel-normalization outlier trim (see _normalizeKernel) fixes what looks
      like an indexing bug in kernel_normalization_ratio_dxw_v4.m's 'manual-unimcd'
      branch: there, the upper-outlier mask is computed from the *sorted* kernel but
      applied by position to the *unsorted* kernel, so it does not actually remove the
      largest values. This implementation applies the mask to the values it was
      computed from, matching the surrounding code's evident intent.
    """

    def __init__(self, lambda_tv: float,
                 iter_count: int = 50000,
                 positivity: bool = True,
                 generate_history: bool = True,
                 early_stop_flag: bool = False,
                 show_progress: bool = False,
                 center_c: float = 1e-3,
                 kernel_regu: float = 0.0,
                 blind: bool = True,
                 adaptive_step: bool = True,
                 x_tol: float = 1e-4, kernel_tol: float = 1e-10,
                 step_scale_x: float = 1e-3, step_scale_kernel: float = 1e-3) -> None:
        """
        Initialization of the model. Mainly prior/regularization params are saved and
        modifications to fit.

        Parameters
        ----------
        lambda_tv : float
            Regularization parameter lambda (article Eq. 4). Deliberately has no
            default: fit quality is highly sensitive to this value (no auto-
            selection via GCV is implemented -- see "Deviations" above), and a
            fixed placeholder default risks silently producing a degenerate fit
            (e.g. the regularization term dwarfing the data term, or vice versa,
            depending on how M/y happen to be scaled). Recommended: sweep a
            geometric range of candidate values and pick the one minimizing a
            data-fit residual or (if ground truth is available) the relative
            inversion error, mirroring the article's own sensitivity analysis
            (Section 2.7.3 / Fig. 8) rather than reusing a value tuned for a
            different dataset or scaling.
        iter_count : int, optional
            Number of iterations of fit-loop. The MATLAB reference uses inner_iter =
            50000 (ETEX_PAMILT_clean.m); kept as the default here since this is a
            gradient-descent scheme that generally needs many iterations.
            The default is 50000.
        positivity : bool, optional
            Whether or not to enforce positivity on x via a hard projection
            (x_hat = x_hat * (x_hat>0)). The MATLAB reference enforces this
            unconditionally.
            The default is True.
        generate_history : bool, optional
            Whether or not to track history.
            The default is True.
        early_stop_flag : bool, optional
            Whether to stop early once x_tol (and, when blind=True, kernel_tol) is
            reached. Functions identically regardless of blind/non-blind. In the
            MATLAB reference, the stopping-criterion block is gated on bdflag
            (blind_pam_test_dxw_v6.m line 236), so non-blind runs there never stop
            early; this parameter's default of False matches that reference behaviour
            for both modes -- set to True to opt into early stopping either way.
            The default is False.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is False.
        center_c : float, optional
            Target center of the correction coefficients k_hat after each
            normalization step (article Eq. 9, "c"). The article determines
            center_c=0.001 empirically (Section 2.4).
            The default is 1e-3.
        kernel_regu : float, optional
            Optional Tikhonov weight on the kernel/correction-coefficient gradient
            (blind_pam_test_dxw_v6.m 'tikh' kernelmethod branch). The article's w-tilde
            subproblem (Eq. 6) is unregularized; the ETEX reference config also sets
            this to 0.
            The default is 0.0.
        blind : bool, optional
            Whether to jointly estimate the correction coefficients k_hat (blind
            deconvolution, bdflag=1 in the MATLAB reference) or keep k_hat fixed at 1
            (standard inversion without joint correction -- the article's "PAMILT
            without correction" / PAMILT1 comparison in Table 2).
            The default is True.
        adaptive_step : bool, optional
            Whether the gradient-descent step size on x_hat/k_hat is renormalized
            each iteration by the current gradient's magnitude
            (step = step_scale/max(|grad|), plus an extra order-of-magnitude snap
            for k_hat). If False, a fixed step size (step_scale_x/step_scale_kernel,
            used directly, unnormalized) is taken every iteration instead --
            matching the MATLAB reference's 'noscaling' mode
            (blind_pam_test_dxw_v6.m lines 81-85, 119-122, 147-149), intended there
            for callers passing an M not already normalized to max entry ~1 (e.g.
            skipping scalePAMILT). The ETEX reference config does not use this mode.
            The default is True.
        x_tol : float, optional
            Relative-change tolerance on x_hat used for early stopping (article
            Table 1 states 1e-3; the MATLAB reference's actual xtol is 1e-4 -- this
            default follows the MATLAB reference, since that is what produced the
            published results).
            The default is 1e-4.
        kernel_tol : float, optional
            Relative-change tolerance on k_hat used for early stopping (article
            Table 1 and the MATLAB reference both use 1e-10).
            The default is 1e-10.
        step_scale_x : float, optional
            Scale factor for the adaptive gradient-descent step size on x_hat
            (blind_pam_test_dxw_v6.m 'sfu'). The ETEX reference config uses 1e-3.
            The default is 1e-3.
        step_scale_kernel : float, optional
            Scale factor for the adaptive gradient-descent step size on k_hat
            (blind_pam_test_dxw_v6.m 'sfk'). The ETEX reference config uses 1e-3.
            The default is 1e-3.
        """

        super().__init__(iter_count=iter_count,
                          positivity=positivity,
                          generate_history=generate_history,
                          flag_check_convergence=early_stop_flag,
                          convergence_limit_iter=1,
                          show_progress=show_progress)

        self.lambda_tv = lambda_tv
        self.center_c = center_c
        self.kernel_regu = kernel_regu

        self._blind = blind
        self._adaptive_step = adaptive_step
        self._x_tol = x_tol
        self._kernel_tol = kernel_tol
        self._step_scale_x = step_scale_x
        self._step_scale_kernel = step_scale_kernel

        self.y, self.M = None, None
        self.p, self.m = None, None
        self.x_hat, self.k_hat = None, None
        self._fit_iter = 0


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
        matches `center` (article Eq. 9).

        Ported from: kernel_normalization_ratio_dxw_v4.m, 'manual-unimcd' branch
        (lines 135-152). The scale is derived from a robust location estimate of the
        positive kernel values: the mean/median blend if the kernel is numerically
        constant, otherwise the reweighted-MCD location (_unimcdLocation) of the
        values remaining after removing upper outliers via the classic 1.5*IQR rule.
        See the class docstring for how this deviates from the literal MATLAB source.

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
        Init before update. Sets up x_hat (zero vector) and k_hat (ratio-based
        initial guess, blind mode only) before optimization starts.

        Ported from: ETEX_PAMILT_clean.m lines 67, 77-90 (initialguess, testkernel).

        Parameters
        ----------
        y : np.array, (p,1)
            vector of measurements.
        M : np.array, (p,m)
            SRS matrix of system.
        """

        self.y = y.reshape(-1)
        self.M = M
        self.p, self.m = M.shape

        self.x_hat = np.zeros(self.m)
        self._fit_iter = 0

        if not self._blind:
            self.k_hat = np.ones(self.p)
            return

        # M @ ones is legitimately 0 for rows/stations with zero combined sensitivity
        # across all release steps (common in sparse, real dispersion matrices) --
        # the resulting 0/0 (NaN) or y/0 (+-Inf) entries are expected and handled
        # immediately below, so the resulting RuntimeWarnings are suppressed here.
        with np.errstate(divide="ignore", invalid="ignore"):
            raw_kernel = self.y / (self.M @ np.ones(self.m))
        raw_kernel = np.nan_to_num(raw_kernel, nan=0.0, posinf=0.0, neginf=0.0)
        # initial normalization targets center=1 (a canonical, center_c-independent
        # scale); subsequent per-iteration normalizations target self.center_c instead
        k0 = self._normalizeKernel(raw_kernel, center=1.0)
        k0[(k0 > 1e6) | (k0 < 1e-2)] = 0.0
        self.k_hat = k0


    def _update_kernel(self) -> None:
        """
        Gradient step on the kernel/correction coefficients k_hat, followed by a
        non-negativity projection and a robust re-normalization. No-op if the model
        was constructed with blind=False (k_hat then stays fixed at 1).

        Reference: blind_pam_test_dxw_v6.m lines 129-165, article Eq. 8 (corrigendum-
        corrected) and Eq. 9.
        """

        if not self._blind:
            return

        Mx = self.M @ self.x_hat
        grad_k = Mx * (Mx * self.k_hat - self.y)
        if self.kernel_regu:
            grad_k = grad_k + self.kernel_regu * self.k_hat * 2

        if self._adaptive_step:
            step = self._step_scale_kernel * np.max(self.k_hat) / max(1e-31, np.max(np.abs(grad_k)))
            order = np.floor(np.log10(step))
            step = step / 10 ** (order + 1)
        else:
            step = self._step_scale_kernel

        self.k_hat = self.k_hat - step * grad_k
        self.k_hat[self.k_hat <= 1e-15] = 0.0
        self.k_hat = np.nan_to_num(self.k_hat, nan=0.0, posinf=0.0, neginf=0.0)
        self.k_hat = self._normalizeKernel(self.k_hat, self.center_c)


    def _fittedValues(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Getter for fitted values: x_hat, k_hat.

        Returns
        -------
        x_hat : np.array, (m,)
            Estimated release profile (point estimate).
        k_hat : np.array, (p,)
            Estimated correction coefficients (diag(W) in the article). All-ones if
            fitted with blind=False.
        """

        return self.x_hat, self.k_hat


    def fit(self, y: np.ndarray, M: np.ndarray) -> Self:
        """
        Main loop of the algorithm: alternates a gradient step on x_hat (implemented
        by the concrete subclass, see _update_x) with a gradient + projection +
        normalization step on k_hat (article Table 1).

        Parameters
        ----------
        y : np.array, (p,)
            measurements, assumed: y = W*M*x + epsilon.
        M : np.array, (p,m)
            SRS matrix (matrix of linear system).
        """

        self._init_update(y, M)

        if self._generate_history:
            self._init_history()

        for iter_i in tqdm(range(self._iter_count), disable=not self._show_progress, desc="Fitting"):
            self._fit_iter = iter_i
            x_prev, k_prev = self.x_hat, self.k_hat

            self._update_x()
            self._update_kernel()

            if self._generate_history:
                self._update_history()

            if self._flag_check_convergence and iter_i > 1:
                # early_stop_flag governs both blind and non-blind runs identically:
                # x_tol is always checked; kernel_tol is checked in addition when
                # blind, since k_hat is never updated (and its relative change is
                # trivially always 0) in non-blind mode.
                x_rel_change = np.linalg.norm(self.x_hat - x_prev) / np.linalg.norm(x_prev)
                stop = x_rel_change <= self._x_tol
                if self._blind:
                    k_rel_change = np.linalg.norm(self.k_hat - k_prev) / np.linalg.norm(k_prev)
                    stop = stop or k_rel_change <= self._kernel_tol
                if stop:
                    break

        if self._generate_history:
            self._history = self.history
        self._fitted = True

        return self


    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Predict y using the fitted point estimate of x_hat and the fitted correction
        coefficients k_hat (article Eq. 14: W @ M @ x, the corrected simulation),
        mirroring GeneralBilinearModel.predict()'s Mtilde @ mu_x pattern. Unlike
        BayesianModelUseInterface.predict(), there is no covariance to derive a
        std-dev band from.

        Note: k_hat is a per-measurement correction, so M must match the measurement
        set (row count/order) the model was fitted on -- same requirement as
        GeneralBilinearModel.predict()'s M/Mh/Mv/Mt.

        Parameters
        ----------
        M : np.array, (p, m)
            SRS matrix to predict upon.
            Matrix must match shape with fitted M.

        Returns
        -------
        y_hat : np.array, (p,)
            Prediction of y.
        """

        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        corrected_M = self.k_hat.reshape(-1, 1) * M
        return corrected_M @ self.x_hat


    def _init_history(self) -> None:
        """
        Init tracking of history for the model.
        """

        self.history = {"x_hat": [], "k_hat": []}


    def _update_history(self) -> None:
        """
        Update history.
        """

        self.history["x_hat"].append(self.x_hat.copy())
        self.history["k_hat"].append(self.k_hat.copy())
