"""
Optimisation bilinear model family (OptimisationBilinear): outer loop of the optimisation bias-correction wrappers.
Check the class description for more details.
"""

import warnings
from collections import deque
from typing import Self

import numpy as np
from tqdm import tqdm

from inversion_toolbox.models.general_model import ConvergenceWarning
from inversion_toolbox.models.bias_corr.general_bilinear_model import BilinearModelUserInterface


class OptimisationBilinear(BilinearModelUserInterface):
    """
    Bilinear-model family used by PAMILTCorrection: wraps an OptimisationModelUserInterface
    inner model (point estimate x_hat), corrected via one multiplicative per-measurement
    correction vector h_hat:

        y ≈ diag(h_hat) M x

    model_inner is assumed to accept fit(y, M, skip_standard_init=...) and to expose
    getFittedValues() -> (x_hat, *_) (only the first element, x_hat, is used here).

    The model runs in the (possibly scaled) space of the M passed to fit(); scale_factor
    maps x_hat back to physical units in getFittedValues(), getHistory() and predict().

    x_hat (n,1) and h_hat (p,1) are stored as column vectors, like in BayesianBilinear;
    getFittedValues() and getHistory() return them flattened, (n,) and (p,).
    """

    def __init__(self, model_inner,
                 scale_factor: float | None = None,
                 iter_count: int = 100, reduced_iter_count_IM: int | None = 10,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 show_progress: bool = True,
                 reduced_warmup_IM: int | None = None,
                 early_stop_flag: bool = True,
                 x_tol: float = 1e-4, kernel_tol: float = 1e-10,
                 x_mean_tol: float = 1e-4, x_mean_window: int = 10) -> None:
        """
        Initialization of interface. Parameters influence fit.

        Parameters
        ----------
        model_inner : child of OptimisationModelUserInterface, e.g. PAMILTSource
            Model used to update x each outer iteration. Must accept
            fit(y, M, skip_standard_init) and expose getFittedValues() -> (x_hat, *_)
            (a 3-tuple, matching OptimisationModelUserInterface._fitted_values();
            only the first element, x_hat, is used here).
        scale_factor : float, optional
            Scaling factor (divisor) of x_hat to obtain x_hat in real physical units.
            Pass the factor returned by the scaling function used on M
            (e.g. general_utils.data_prep.scaleDataPAMILT).
            Or set this to 1.0 to show that no scaling was done
            and that x_hat doesn't need post processing.
            Left at None (the default), a warning is emitted that the model is
            being run on unscaled data and 1.0 is used.
            The default is None.
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 100.
        reduced_iter_count_IM : None/int, optional
            None = does no reduction.
            int = sets value of iter_count in model_inner to the value passed (after first iteration).
            The default is 10.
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
            The default is True.
        reduced_warmup_IM : None/int, optional
            None = does no reduction (compatible with models without warmup).
            int = sets value of warmup in model_inner to the value passed (after first iteration).
            Set this parameter to non-None value only for Gibbs inner model.
            The default is None.
        early_stop_flag : bool, optional
            Whether to stop the outer fit loop early, stops once EITHER:
                - x_hat's relative change between consecutive
                outer iterations drops below x_tol,
                - OR h_hat's drops below kernel_tol,
                - OR the mean of x_hat's relative change over the last
                x_mean_window iterations drops below x_mean_tol.
            When the loop stops early, the convergence check is skipped.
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

        super().__init__(model_inner, iter_count=iter_count, reduced_iter_count_IM=reduced_iter_count_IM,
                         generate_history=generate_history,
                         flag_check_convergence=flag_check_convergence, convergence_limit_iter=convergence_limit_iter,
                         show_progress=show_progress, reduced_warmup_IM=reduced_warmup_IM)

        if scale_factor is None:
            scale_factor = 1
            # stacklevel=3: points at the user's call (user -> leaf __init__ -> this __init__)
            warnings.warn(
                f"{type(self).__name__} is being ran on unscaled data (scale factor is left on "
                "default 1.0) - it works better with scaled data",
                stacklevel=3,
            )

        if not scale_factor > 0:
            raise ValueError(f"scale_factor must be > 0, got {scale_factor}.")
        self.scale_factor = scale_factor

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


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Init before update. Sets up variables before optimisation starts.
        The initial guess of h_hat (and the matching M_tilde) is set in the child class.

        Parameters
        ----------
        y : np.array, (p,)
            vector of measurements.
        M : np.array, (p,n)
            SRS matrix of system.
        """

        super()._init_update(y, M)

        self.h_hat = None


    def fit(self, y: np.ndarray, M: np.ndarray) -> Self:
        """
        Fits model_inner (the x-update) and the correction coefficients
        h_hat in alternation.
        This class also provides option for early stopping when early_stop_flag=True.

        Parameters
        ----------
        y : np.array, (p,)
            measurements, assumed: y = diag(h)*M*x + epsilon.
        M : np.array, (p,n)
            SRS matrix (matrix of linear system).

        Returns
        -------
        self
        """

        self._fitted = False
        self._init_update(y, M)

        if self._flag_check_convergence:
            self._reset_convergence_state()

        if self._generate_history:
            self._init_history()

        skip_init = False
        stopped_early = False
        x_rel_change_window = deque(maxlen=self._x_mean_window)

        # Only the outer loop reports progress; silence the inner model's own bar
        self.model_inner._show_progress = False

        for iter_i in tqdm(range(self._iter_count), disable=not self._show_progress, desc="Bias correction fit"):
            x_prev, h_prev = self.x_hat, self.h_hat

            self.model_inner = self.model_inner.fit(y.reshape(-1), self.M_tilde, skip_standard_init=skip_init)
            # stored as a column vector (n,1), like BayesianBilinear
            x_hat, _, _ = self.model_inner.getFittedValues()
            self.x_hat = x_hat.reshape(-1, 1)

            if self._reduced_iter_count is not None:
                self.model_inner._iter_count = self._reduced_iter_count

            if self._reduced_warmup_IM is not None:
                self.model_inner.warmup = self._reduced_warmup_IM

            self._fit_bias_corr()

            skip_init = True

            if self._flag_check_convergence:
                if iter_i >= self._iter_count - self._iter_check_history:
                    self._convergence_hist()

            if self._generate_history:
                self._update_history()

            if self._early_stop_flag and iter_i > 1:
                x_rel_change = np.linalg.norm(self.x_hat - x_prev) / np.linalg.norm(x_prev)
                h_rel_change = np.linalg.norm(self.h_hat - h_prev) / np.linalg.norm(h_prev)
                # early stop if either converges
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
            if not stopped_early:
                self._convergence_check()

        return self


    def _fitted_values(self) -> tuple[np.ndarray, np.ndarray]:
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
            Estimated correction coefficients.
        """

        return (self.x_hat / self.scale_factor).reshape(-1), self.h_hat.reshape(-1)


    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Predict y using the fitted point estimate of x_hat (in physical units,
        i.e. divided by scale_factor, same as getFittedValues()) and the fitted
        correction coefficients h_hat: diag(h_hat) @ M @ x_hat, mirroring
        BayesianBilinear.predict()'s Mtilde @ mu_x pattern.

        Note: pass the ORIGINAL (unscaled) SRS matrix M - the prediction is then in
        the original units of y. h_hat is a per-measurement correction, so M must
        match the measurement set (row count/order) the model was fitted on.

        Parameters
        ----------
        M : np.array, (p, n)
            Original (unscaled) SRS matrix to predict upon.
            Matrix must match shape with fitted M.

        Raises
        ------
        ValueError
            If model was not fitted.

        Returns
        -------
        y_hat : np.array, (p,)
            Prediction of y.
        """

        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        corrected_M = self.h_hat * M
        return (corrected_M @ (self.x_hat / self.scale_factor)).reshape(-1)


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

        if not converged_x:
            warnings.warn("Not converged on sum of elements of x_hat. (Difference larger than 1%.)", ConvergenceWarning, stacklevel=3)
        if not converged_h:
            warnings.warn("Not converged on sum of elements of h_hat. (Difference larger than 1%.)", ConvergenceWarning, stacklevel=3)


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

        self.history["x_hat"].append((self.x_hat / self.scale_factor).reshape(-1))
        self.history["h_hat"].append(self.h_hat.reshape(-1).copy())
