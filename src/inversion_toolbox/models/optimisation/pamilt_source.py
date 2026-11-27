"""
PAMILT source model (PAMILTSource): L1 and total-variation regularized x-update of PAMILT.
Check the class description for more details.
"""

import warnings

import numpy as np

from inversion_toolbox.models import model_utils
from inversion_toolbox.models.optimisation.general_optimisation_x import GeneralOptimisationX


class PAMILTSource(GeneralOptimisationX):
    """
    Update of x from PAMILT (Projected Alternating MInimization), regularized by the L1-norm and total variation (TV).
    Presented as a part of PAMILT at (DOI): https://doi.org/10.1016/j.jhazmat.2022.129806
    and as its own algorithm at (DOI): https://doi.org/10.1016/j.envpol.2022.120814
    Follows the corrigendum https://doi.org/10.1016/j.jhazmat.2022.130611 (Eq. 7-8): elementwise sign(.), not a global-L2-norm-normalized gradient.

    Serves as the inner model of PAMILTCorrection (full PAMILT) and can be combined with other bias-correction types.

    Attributes
    ----------
    x_hat : np.ndarray, (n, 1)
        Point estimate of x in the scaled space, i.e. not yet divided by
        scale_factor. getFittedValues() and predict() return it in physical units.
    xxT_hat : np.ndarray, (n, n)
        Outer product x_hat x_hat^T in the scaled space, set at the end of fit()
        for use inside PAMILTCorrection.
    lambda_reg : float
        Regularization parameter used by the last fit() call: the value passed to
        the constructor, or the one selected by Generalized Cross-Validation when
        lambda_reg=None was passed.
    history : dict or None
        Per-iteration x_hat in physical units, filled by fit() when
        generate_history=True. Read it with getHistory().
    """

    def __init__(self, lambda_reg: float | None = None,
                 scale_factor: float = None,
                 iter_count: int = 10_000,
                 positivity: bool = False,
                 generate_history: bool = True,
                 early_stop_flag: bool = False,
                 show_progress: bool = True,
                 x_tol: float = 1e-4,
                 step_scale_x: float = 1e-3,
                 alpha: float = 0.1,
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
        scale_factor : float or None, optional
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
            The default is True.
        x_tol : float, optional
            Relative-change tolerance on x_hat used for early stopping.
            The default is 1e-4.
        step_scale_x : float, optional
            Scale factor for the gradient-descent step size on x_hat.
            The step is renormalized each iteration by the current gradient's
            magnitude (``step = step_scale_x/max(|grad|)``).
            The default is 1e-3.
        alpha : float, optional
            Weight of the L1-norm (sparsity) term relative to the TV (piecewise-
            constant) term.
            Default is taken from the original article, can be found empirically.
            The default is 0.1.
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


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Same as GeneralOptimisationX._init_update, plus validating n > 1: the TV term (model_utils.gradFwd/gradAdj) takes
        differences between adjacent elements of x_hat, so for a single-element
        x_hat it is identically zero and PAMILT's L1+TV mix is degenerate.
        Checked once here rather than on every _update_x() call, since n is
        fixed for the lifetime of a fit() call.

        Parameters
        ----------
        y : np.ndarray, (p,)
            vector of measurements.
        M : np.ndarray, (p,n)
            SRS matrix of system.
        """

        super()._init_update(y, M)
        if self.n <= 1:
            raise ValueError(
                f"PAMILTSource requires n > 1 (the TV term needs at least 2 "
                f"source-grid elements to take a difference between); got n={self.n}."
            )


    def _update_x(self) -> None:
        """
        Gradient step on x_hat (source estimate) combining L1 and TV penalties,
        followed by a positivity projection when self._positivity is set.
        """

        grad_data = self.MTM @ self.x_hat - self.M.T @ self.y
        grad_regu = (self.alpha * np.sign(self.x_hat)
                     + (1 - self.alpha) * model_utils.gradAdj(np.sign(model_utils.gradFwd(self.x_hat))))
        grad_x = grad_data + self.lambda_reg * grad_regu

        # Adaptive step: renormalized by gradient magnitude
        step = self._step_scale_x / max(1e-31, np.max(np.abs(grad_x)))
        self.x_hat = self.x_hat - step * grad_x

        if self._positivity:
            self.x_hat = self.x_hat * (self.x_hat > 0)


    def _regularization_value(self) -> float:
        """
        Value of the L1+TV regularization term at the current x_hat:
        lambda_reg * (alpha*||x_hat||_1 + (1-alpha)*||gradFwd(x_hat)||_1),
        the same penalty _update_x takes a gradient step on.

        Returns
        -------
        float
            Regularization term value.
        """

        l1_term = np.sum(np.abs(self.x_hat))
        tv_term = np.sum(np.abs(model_utils.gradFwd(self.x_hat)))
        return float(self.lambda_reg * (self.alpha * l1_term + (1 - self.alpha) * tv_term))


    def _fitted_values(self) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Same as GeneralOptimisationX._fitted_values, but x_hat is divided by
        self.scale_factor first, so the released-mass estimate is reported in
        physical units (see scale_factor in __init__). With the default
        scale_factor=1.0 this is a no-op. sigma_x_hat stays a zero placeholder;
        the third element stays the scaled-space regularization value (the
        quantity _update_x actually penalizes).

        Returns
        -------
        x_hat : np.ndarray, (n,)
            Estimated release profile, scaled-space iterate divided by scale_factor.
        sigma_x_hat : np.ndarray, (n,n)
            Fixed zero placeholder -- not a real covariance.
        reg_value : float
            Value of the L1+TV regularization term at the scaled-space x_hat.
        """

        x_hat_scaled, sigma_x_hat, reg_value = super()._fitted_values()
        return x_hat_scaled / self.scale_factor, sigma_x_hat, reg_value


    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Same as GeneralOptimisationX.predict, but uses x_hat divided by
        self.scale_factor (the physical-unit estimate, same as getFittedValues()).

        Note: pass the ORIGINAL (unscaled) SRS matrix M - the prediction is then in
        the original units of y.

        Parameters
        ----------
        M : np.ndarray, (p, n)
            Original (unscaled) SRS matrix to predict upon.
            Matrix must match at least with n to the matrix model was fitted upon.

        Raises
        ------
        ValueError
            If model was not fitted.

        Returns
        -------
        y_hat : np.ndarray, (p,)
            Prediction of y.
        """

        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        return (M @ (self.x_hat / self.scale_factor)).reshape(-1)


    def _update_history(self) -> None:
        """
        Same as GeneralOptimisationX._update_history, but stores x_hat divided by
        self.scale_factor so getHistory()["x_hat"] is on the same (physical)
        scale as getFittedValues() (see scale_factor in __init__). With the
        default scale_factor=1.0 this matches the base behaviour.
        """

        self.history["x_hat"].append((self.x_hat / self.scale_factor).reshape(-1))
