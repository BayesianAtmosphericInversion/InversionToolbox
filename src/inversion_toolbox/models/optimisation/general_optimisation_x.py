"""
Base point-estimate gradient-descent model for x (GeneralOptimisationX), without covariance.
Check the class description for more details.
"""

import warnings
from typing import Self

import numpy as np
from tqdm import tqdm

from inversion_toolbox.models import model_utils
from inversion_toolbox.models.general_optimisation_model import OptimisationModelUserInterface
from inversion_toolbox.models.general_model import ConvergenceWarning


class GeneralOptimisationX(OptimisationModelUserInterface):
    """
    General base for point-estimate x-only optimisation models: iterative
    gradient descent on x given a fixed system matrix M.

    This, unlike Bayesian models, return only a point-estimate x_hat.
    """

    def __init__(self, lambda_reg: float | None = None,
                 iter_count: int = 10_000,
                 positivity: bool = False,
                 generate_history: bool = True,
                 early_stop_flag: bool = False,
                 show_progress: bool = True,
                 x_tol: float = 1e-4,
                 step_scale_x: float = 1e-3,
                 flag_check_convergence: bool = False,
                 convergence_limit_iter: int = 20) -> None:
        """
        Initialization of the model. Mainly prior/regularization params are saved and
        modifications to fit.

        Parameters
        ----------
        lambda_reg : float or None, optional
            Regularization parameter lambda. If set to None (the default),
            it is auto-selected once per fit() call via Generalized Cross-Validation on M.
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
            Whether to stop the fit loop early once x_tol is reached. Independent of
            flag_check_convergence: this one actually breaks out of fit(); the other
            only warns after the full iter_count has run.
            The default is False.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is True.
        x_tol : float, optional
            Relative-change tolerance on x_hat used for early stopping.
            The default is 1e-4.
        step_scale_x : float, optional
            Scale factor for the gradient-descent step size on x_hat.
            The default is 1e-3.
        flag_check_convergence : bool, optional
            Whether to check, at the end of fit(), whether x_hat has converged over
            the last convergence_limit_iter iterations.
            The default is False.
        convergence_limit_iter : int, optional
            Number of iterations to check history over for flag_check_convergence.
            Does nothing when flag_check_convergence is False.
            Must be at lower or equal than iter_count.
            The default is 20.
        """

        super().__init__(iter_count=iter_count,
                          positivity=positivity,
                          generate_history=generate_history,
                          flag_check_convergence=flag_check_convergence,
                          convergence_limit_iter=convergence_limit_iter,
                          show_progress=show_progress)

        self.lambda_reg = lambda_reg
        self._lambda_reg_requested = lambda_reg

        self._x_tol = x_tol
        self._step_scale_x = step_scale_x
        self._early_stop_flag = early_stop_flag

        self.y, self.M = None, None
        self.p, self.n = None, None
        self.x_hat = None
        self.MTM = None
        self.xxT_hat = None
        self._fit_iter = -1

        # Convergence is judged on the cumulative L1 movement of x_hat across the
        # check window, relative to its final value -- see _convergence_hist/_check.
        self._iter_convergence = -1
        self._convergence_x_prev = None
        self._convergence_x_movement = 0.0
        self._convergence_hist_calls = 0
        self._allowed_deviance_norm_x = 0.01

        if self._flag_check_convergence:
            if self._iter_check_history > self._iter_count:
                raise ValueError("convergence_limit_iter must be lower or equal than self.iter_count")


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Init before update. Sets up x_hat (zero column vector) before optimisation
        starts, and (re-)selects lambda_reg via GCV if it was requested as None.

        y and x_hat are stored as column vectors, (p,1) and (n,1), matching the
        Bayesian models; getFittedValues()/predict()/getHistory() return flat arrays.

        Parameters
        ----------
        y : np.ndarray, (p,)
            vector of measurements.
        M : np.ndarray, (p,n)
            SRS matrix of system.
        """

        self.y = np.array(y).reshape(-1, 1)
        self.M = np.array(M)
        self.p, self.n = M.shape

        if self._lambda_reg_requested is None:
            # Default GCV selection by original author
            U, s = model_utils.csvd(self.M)
            self.lambda_reg = model_utils.gcv(U, s, self.y.reshape(-1))
        else:
            self.lambda_reg = self._lambda_reg_requested

        self.x_hat = np.zeros((self.n, 1))
        # -1 so the loop's pre-increment counts iter correctly
        self._fit_iter = -1


    def _init_bilinear_prep(self, M: np.ndarray, MTM: np.ndarray | None = None,
                            omega_hat: float | None = None) -> None:
        """
        Additional init part for bilinear model.
        To be fully compatible, model needs to take in matrix M, MTM and omega_hat.
        As optimisation-based methods don't have omega_hat, it is discarded.

        Parameters
        ----------
        M : np.ndarray, (p,n)
            SRS matrix of system (current outer-loop-corrected matrix).
        MTM : np.ndarray, (n,n), optional
            Second moment of M. If None, calculated by M.T @ M.
            The default is None.
        omega_hat : float, optional
            Precision term for compatibility with Bayesian models.
            The default is None.
        """

        self.M = M.copy()
        self.p, self.n = self.M.shape

        self.MTM = MTM
        if self.MTM is None:
            self.MTM = self.M.T @ self.M


    def _regularization_value(self) -> float:
        """
        Value of the regularization term at the current x_hat.

        Base implementation returns 0.0 (no regularization); override in
        subclasses that add one (e.g. PAMILTSource's L1+TV penalty).

        Returns
        -------
        float
            Regularization term value. Always 0.0 here.
        """

        return 0.0


    def _fitted_values(self) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Getter for fitted values: x_hat, sigma_x_hat, reg_value.

        sigma_x_hat is a fixed zero-matrix placeholder, not a real estimate.
        Compatible with Bayesian models.

        The third element represents value of regularization term instead of omega_hat.

        Returns
        -------
        x_hat : np.ndarray, (n,)
            Estimated release profile (point estimate).
        sigma_x_hat : np.ndarray, (n,n)
            Fixed zero placeholder -- not a real covariance.
        reg_value : float
            Value of the regularization term at x_hat (see _regularization_value()).
            0.0 for models with no regularization term.
        """

        return self.x_hat.reshape(-1), np.zeros((self.n, self.n)), self._regularization_value()


    def fit(self, y: np.ndarray, M: np.ndarray, MTM: np.ndarray | None = None,
            omega_hat: float | None = None, skip_standard_init: bool = False) -> Self:
        """
        Main loop of the algorithm: repeated gradient steps on x_hat.

        Parameters
        ----------
        y : np.ndarray, (p,)
            measurements, assumed: y = M*x + epsilon.
        M : np.ndarray, (p,n)
            SRS matrix (matrix of linear system).
        MTM : np.ndarray, (n,n), optional
            Second moment of M. If None, calculated by M.T @ M.
            The default is None.
        omega_hat : float, optional
            Accepted for BayesianModelUserInterface.fit() signature
            compatibility.
            The default is None.
        skip_standard_init : bool, optional
            Whether to skip the standard init (resetting x_hat to zero and
            re-running GCV if lambda_reg was requested as None).
            Used for the inner-model role for bias_corr.
            The default is False.

        Raises
        ------
        ValueError
            If skip_standard_init is True but the model has not been fitted yet.
        """

        # Warm start needs the state of a previous, completed fit
        if skip_standard_init and not self._fitted:
            raise ValueError("skip_standard_init=True requires a previously fitted model; "
                             "call fit() with skip_standard_init=False first.")
        self._fitted = False

        if not skip_standard_init:
            self._init_update(y, M)
        self._init_bilinear_prep(M, MTM=MTM, omega_hat=omega_hat)

        if self._flag_check_convergence:
            self._reset_convergence_state()

        if self._generate_history:
            self._init_history()

        for iter_i in tqdm(range(self._iter_count), disable=not self._show_progress, desc="Fitting"):
            self._fit_iter += 1
            x_prev = self.x_hat

            self._update_x()

            if self._generate_history:
                self._update_history()

            if self._flag_check_convergence:
                if iter_i >= self._iter_count - self._iter_check_history:
                    self._convergence_hist()

            if self._early_stop_flag and iter_i > 1:
                x_rel_change = np.linalg.norm(self.x_hat - x_prev) / np.linalg.norm(x_prev)
                if x_rel_change <= self._x_tol:
                    break

        # For bilinear-wrapper compatibility
        self.xxT_hat = np.outer(self.x_hat, self.x_hat)

        if self._generate_history:
            self._history = self.history
        self._fitted = True

        if self._flag_check_convergence:
            if self._convergence_hist_calls >= self._iter_check_history:
                self._convergence_check()
            else:
                # Either iter_count was too small to fill the check window, or
                # early_stop_flag broke out of the loop before it filled: skip rather
                # than compare against a not-fully-populated window.
                warnings.warn(
                    f"Skipping convergence check: only {self._convergence_hist_calls} of "
                    f"{self._iter_check_history} check-window iterations ran this fit() call "
                    "(iter_count too small, or early_stop_flag broke out of the loop early).",
                    ConvergenceWarning, stacklevel=2,
                )

        return self


    def _reset_convergence_state(self) -> None:
        """
        Reset convergence-tracking state so that a fit() call is judged only on its own
        iteration history, not on leftover values from a previous fit() call on this instance
        (relevant since the bilinear wrapper re-fits the same inner model every outer iteration).
        """

        self._iter_convergence = -1
        self._convergence_x_prev = None
        self._convergence_x_movement = 0.0
        self._convergence_hist_calls = 0


    def _convergence_hist(self) -> None:
        """
        Historization for convergence.

        Accumulates the L1 movement of x_hat between consecutive iterations of the
        check window, instead of storing every snapshot -- see
        VBLinearBayesian._convergence_hist (models/vb_lin/vb_linear_bayesian.py) for why.
        """

        self._iter_convergence = (self._iter_convergence + 1) % self._iter_check_history
        self._convergence_hist_calls += 1

        x_now = self.x_hat.reshape(-1)
        if self._convergence_x_prev is not None:
            self._convergence_x_movement += np.linalg.norm(x_now - self._convergence_x_prev, 1)
        self._convergence_x_prev = x_now.copy()


    def _convergence_check(self) -> None:
        """
        Check of convergence based on the cumulative movement of x_hat across the check
        window, relative to its final (most recent) value. Only warns -- unlike
        early_stop_flag, this never stops fit() early.
        """

        converged_x = self._convergence_x_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_x_prev, 1)

        if not converged_x:
            warnings.warn("Not converged on sum of elements of x_hat. (Difference larger than 1%.)", ConvergenceWarning, stacklevel=3)


    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Predict y using the fitted point estimate of x_hat (M @ x_hat). Unlike
        BayesianModelUserInterface.predict(), there is no covariance to derive a
        std-dev from.

        Parameters
        ----------
        M : np.ndarray, (p, n)
            SRS matrix to predict upon.
            Matrix must match at least with n to the matrix model was fitted upon.

        Returns
        -------
        y_hat : np.ndarray, (p,)
            Prediction of y.
        """

        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        return (M @ self.x_hat).reshape(-1)


    def _init_history(self) -> None:
        """
        Init tracking of history for the model.
        """

        self.history = {"x_hat": []}


    def _update_history(self) -> None:
        """
        Update history.
        """

        self.history["x_hat"].append(self.x_hat.reshape(-1).copy())
