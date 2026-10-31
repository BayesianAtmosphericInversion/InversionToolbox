import warnings

import numpy as np

import models.model_utils as model_utils
from models.optimization.general_optimization_x import GeneralOptimizationX


class PAMILTSource(GeneralOptimizationX):
    """
    Update of x from PAMILT (Projected Alternating MInimization) model.
    Updates x by utilizaing L1-norm and uses total variation (TV) regularized x-update.
    Presented as a part of PAMILT at (DOI): https://doi.org/10.1016/j.jhazmat.2022.129806
    But also presented as its own algorithm at (DOI): https://doi.org/10.1016/j.envpol.2022.120814

    Note: see corrigendum https://doi.org/10.1016/j.jhazmat.2022.130611 for the Eq. 7-8
    fix this implementation already follows: the update uses elementwise sign(.),
    not a global-L2-norm-normalized gradient

    This represents only the update of x from PAMILT model, for the PAMILT implementation see PAMILTCorrection.
    This serves as the inner model for PAMILTCorrection.
    This allows experiments of mixing different bias correction types with different update_x forms.

    When fit() is given a matrix scaled by general_utils.data_prep.scaleDataPAMILT, pass that
    function's returned scale factor as scale_factor= so getFittedValues()/getHistory()
    report x_hat directly in physical release units, with no manual post-fit rescaling.
    """

    def __init__(self, lambda_reg: float | None = None,
                 scale_factor: float = None,
                 iter_count: int = 10_000,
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
        lambda_reg : float or None, optional
            Regularization parameter lambda. If set to None (the default),
            it is auto-selected once per fit() call via Generalized Cross-Validation on M.
            The default is None.
        scale_factor : float, optional
            Scaling factor (divisor) of x_hat to obtain x_hat in real physical units.
            Pass the factor returned by general_utils.data_prep.scaleDataPAMILT.
            Or set this to 1.0 to show that no scaling was done
            and that x_hat doesn't need post processing.
            Left at None (the default), a warning is emitted that PAMILTSource is
            being run on unscaled data.
            The default is None.
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 10_000.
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
            Must be at lower or equal than iter_count.
            The default is 20.
        """

        super().__init__(lambda_reg=lambda_reg,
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
        if scale_factor is None:
            scale_factor = 1
            warnings.warn(
                "PAMILTSource is being ran on unscaled data (scale factor is left on "
                "default 1.0) - PAMILT works better with scaled data",
                stacklevel=2,
            )

        if not scale_factor > 0:
            raise ValueError(f"scale_factor must be > 0, got {scale_factor}.")
        self.scale_factor = scale_factor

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

        Also validates n > 1: the TV term (model_utils.gradFwd/gradAdj) takes
        differences between adjacent elements of x_hat, which is undefined for
        a single-element x_hat -- model_utils.gradAdj would otherwise raise an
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
                f"PAMILTSource requires n > 1 (the TV term needs at least 2 "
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
                     + (1 - self._current_alpha) * model_utils.gradAdj(np.sign(model_utils.gradFwd(self.x_hat))))
        grad_x = grad_data + self.lambda_reg * grad_regu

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
        lambda_reg * (current_alpha*||x_hat||_1 + (1-current_alpha)*||gradFwd(x_hat)||_1),
        the same penalty _update_x takes a gradient step on. Uses
        self._current_alpha, so a varying_ratio-decayed alpha is reflected in
        the value returned after fit() completes.

        Returns
        -------
        float
            Regularization term value.
        """

        l1_term = np.sum(np.abs(self.x_hat))
        tv_term = np.sum(np.abs(model_utils.gradFwd(self.x_hat)))
        return float(self.lambda_reg * (self._current_alpha * l1_term + (1 - self._current_alpha) * tv_term))


    def _fitted_values(self) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Same as GeneralOptimizationX._fitted_values, but x_hat is divided by
        self.scale_factor first, so the released-mass estimate is reported in
        physical units (see scale_factor in __init__). With the default
        scale_factor=1.0 this is a no-op. sigma_x_hat stays a zero placeholder;
        the third element stays the scaled-space regularization value (the
        quantity _update_x actually penalizes).

        Returns
        -------
        x_hat : np.array, (n,)
            Estimated release profile, scaled-space iterate divided by scale_factor.
        sigma_x_hat : np.array, (n,n)
            Fixed zero placeholder -- not a real covariance.
        reg_value : float
            Value of the L1+TV regularization term at the scaled-space x_hat.
        """

        x_hat_scaled, sigma_x_hat, reg_value = super()._fitted_values()
        return x_hat_scaled / self.scale_factor, sigma_x_hat, reg_value


    def _update_history(self) -> None:
        """
        Same as GeneralOptimizationX._update_history, but stores x_hat divided by
        self.scale_factor so getHistory()["x_hat"] is on the same (physical)
        scale as getFittedValues() (see scale_factor in __init__). With the
        default scale_factor=1.0 this matches the base behaviour.
        """

        self.history["x_hat"].append(self.x_hat / self.scale_factor)
