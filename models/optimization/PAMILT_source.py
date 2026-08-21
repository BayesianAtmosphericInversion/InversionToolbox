import numpy as np

import models.modelUtils as modelUtils
from models.optimization.GeneralOptimizationX import GeneralOptimizationX

# TODO přejmenovat lambda_tv na lambda_regu

class PAMILT_source(GeneralOptimizationX):
    """
    Update of x from PAMILT (Projected Alternating MInimization) model.
    Updates x by utilizaing L1-norm and uses total variation (TV) regularized x-update.
    Presented at (DOI): https://doi.org/10.1016/j.jhazmat.2022.129806

    Note: see corrigendum https://doi.org/10.1016/j.jhazmat.2022.130611 for the Eq. 7-8
    fix this implementation already follows: the update uses elementwise sign(.),
    not a global-L2-norm-normalized gradient

    This represents only the update of x from PAMILT model, for the PAMILT implementation see PAMILT_correction.
    This serves as the inner model for PAMILT_correction.
    This allows experiments of mixing different bias correction types with different update_x forms.
    """

    def __init__(self, lambda_tv: float | None = None,
                 iter_count: int = 1,
                 positivity: bool = False,
                 generate_history: bool = True,
                 early_stop_flag: bool = False,
                 show_progress: bool = False,
                 adaptive_step: bool = True,
                 x_tol: float = 1e-4,
                 step_scale_x: float = 1e-3,
                 alpha: float = 0.1,
                 varying_ratio: bool = False,
                 varying_ratio_iter: int = 100,
                 varying_ratio_ratio: float = 0.999,
                 flag_check_convergence: bool = False,
                 convergence_limit_iter: int = 20) -> None:
        """
        Initialization of the model.
        Mainly constants and modifications to fit.

        Parameters
        ----------
        lambda_tv : float or None, optional
            Regularization parameter lambda. If set to None (the default),
            it is auto-selected once per fit() call via Generalized Cross-Validation on M.
            The default is None.
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default value was chosen to match PAMILT's algorithm defaults via call:
                PAMILT_correction(model_inner=PAMILT_source(...),...).
            The default is 1.
        positivity : bool, optional
            Whether or not to enforce positivity on x via a hard projection.
            The default is False.
        generate_history : bool, optional
            Whether or not to track history.
            The default is True.
        early_stop_flag : bool, optional
            Whether to stop early once x_tol is reached.
            The default is False.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is False.
        adaptive_step : bool, optional
            Whether the gradient-descent step size is renormalized each
            iteration by the current gradient's magnitude
            (step = step_scale_x/max(|grad|)).
            If False, a fixed step size (unnormalized step_scale_x) is used.
            The default is True.
        x_tol : float, optional
            Relative-change tolerance on x_hat used for early stopping.
            The default is 1e-4.
        step_scale_x : float, optional
            Scale factor for the gradient-descent step size on x_hat.
            The default is 1e-3.
        alpha : float, optional
            Weight of the L1-norm (sparsity) term relative to the TV (piecewise-
            constant) term.
            Default is taken from the original article, can be found empirically.
            The default is 0.1.
        varying_ratio : bool, optional
            Whether alpha (or 1-alpha) decays by a factor of varying_ratio_ratio every
            varying_ratio_iter iterations, shifting the L1/TV balance over the
            course of the fit.
            If the starting alpha > 0, then alpha decays.
            If the starting alpha <= 0, then (1-alpha) decays instead.
            Following implementation provided by PAMILT's author.
            The default is False.
        varying_ratio_iter : int, optional
            Number of iterations between each decay step of varying_ratio.
            Does nothing when varying_ratio is False.
            The default is 100.
        varying_ratio_ratio : float, optional
            Multiplicative decay factor applied every decay by varying_ratio.
            Does nothing when varying_ratio is False.
            The default is 0.999.
        flag_check_convergence : bool, optional
            Whether to check, at the end of fit(), whether x_hat has converged over
            the last convergence_limit_iter iterations, warning (not stopping) if not.
            Independent of early_stop_flag, which actually breaks the loop early.
            The default is False.
        convergence_limit_iter : int, optional
            Number of iterations to check history over for flag_check_convergence.
            Does nothing when flag_check_convergence is False.
            Must be at maximum 1 lower than iter_count.
            The default is 20.
        """

        super().__init__(lambda_tv=lambda_tv,
                          iter_count=iter_count,
                          positivity=positivity,
                          generate_history=generate_history,
                          early_stop_flag=early_stop_flag,
                          show_progress=show_progress,
                          adaptive_step=adaptive_step,
                          x_tol=x_tol,
                          step_scale_x=step_scale_x,
                          flag_check_convergence=flag_check_convergence,
                          convergence_limit_iter=convergence_limit_iter)

        self.alpha = alpha
        self._varying_ratio = varying_ratio
        self._varying_ratio_iter = varying_ratio_iter
        self._varying_ratio_ratio = varying_ratio_ratio
        self._current_alpha = alpha


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Same as GeneralOptimizationX._init_update, plus resetting the L1/TV mix
        ratio (self._current_alpha) to self.alpha at the start of each fit()
        call, so a previous fit's decay (see varying_ratio) doesn't carry over.

        Also validates n > 1: the TV term (modelUtils.gradFwd/gradAdj) takes
        differences between adjacent elements of x_hat, which is undefined for
        a single-element x_hat -- modelUtils.gradAdj would otherwise raise an
        IndexError deep inside _update_x. Checked once here rather than on
        every _update_x()/gradAdj() call, since n is fixed for the lifetime of
        a fit() call and gradAdj is only ever used by this class.

        Parameters
        ----------
        y : np.array, (p,)
            vector of measurements.
        M : np.array, (p,n)
            SRS matrix of system.
        """

        super()._init_update(y, M)
        if self.n <= 1:
            raise ValueError(
                f"PAMILT_source requires n > 1 (the TV term needs at least 2 "
                f"source-grid elements to take a difference between); got n={self.n}."
            )
        self._current_alpha = self.alpha


    def _update_x(self) -> None:
        """
        Gradient step on x_hat (source estimate) combining L1 and TV penalties,
        followed by a positivity projection when self._positivity is set.

        Also updates alpha (or 1-alpha) decay when self._varying_ratio is set.
        """

        if self._varying_ratio and (self._fit_iter + 1) % self._varying_ratio_iter == 0:
            if self.alpha > 0:
                self._current_alpha *= self._varying_ratio_ratio
            else:
                self._current_alpha = 1 - (1 - self._current_alpha) * self._varying_ratio_ratio

        grad_data = self.MTM @ self.x_hat - self.M.T @ self.y
        grad_regu = (self._current_alpha * np.sign(self.x_hat)
                     + (1 - self._current_alpha) * modelUtils.gradAdj(np.sign(modelUtils.gradFwd(self.x_hat))))
        grad_x = grad_data + self.lambda_tv * grad_regu

        if self._adaptive_step:
            step = self._step_scale_x / max(1e-31, np.max(np.abs(grad_x)))
        else:
            step = self._step_scale_x
        self.x_hat = self.x_hat - step * grad_x

        if self._positivity:
            self.x_hat = self.x_hat * (self.x_hat > 0)


    def _regularization_value(self) -> float:
        """
        Value of the L1+TV regularization term at the current x_hat:
        lambda_tv * (current_alpha*||x_hat||_1 + (1-current_alpha)*||gradFwd(x_hat)||_1),
        the same penalty _update_x takes a gradient step on. Uses
        self._current_alpha, so a varying_ratio-decayed alpha is reflected in
        the value returned after fit() completes.

        Returns
        -------
        float
            Regularization term value.
        """

        l1_term = np.sum(np.abs(self.x_hat))
        tv_term = np.sum(np.abs(modelUtils.gradFwd(self.x_hat)))
        return float(self.lambda_tv * (self._current_alpha * l1_term + (1 - self._current_alpha) * tv_term))
