"""
Bayesian model interface (BayesianModelUserInterface), shared linear Bayesian model state
(LinearBayesianModel) and ConvergenceWarning. Check the class descriptions for more details.
"""

import warnings
from abc import ABC, abstractmethod
from typing import Self

import numpy as np

from inversion_toolbox.models.model_user_interface import ModelUserInterface


class ConvergenceWarning(UserWarning):
    """
    Warning that represents convergence warning.
    """


# Show every ConvergenceWarning by default (not only once per code location).
# Appended (append=True) to the end of the filter list, so any filter the user sets
# (e.g. warnings.filterwarnings("ignore", category=ConvergenceWarning)) still takes precedence.
warnings.filterwarnings("always", category=ConvergenceWarning, append=True)


class BayesianModelUserInterface(ModelUserInterface, ABC):
    """
    Abstract class that contains the Bayesian-model programmer-interface.

    Extends ModelUserInterface with the bookkeeping shared by the VB and Gibbs
    families (positivity flag, prior guess x_0, convergence-tracking state) and
    the posterior-covariance-based predict()/_fitted_values() contract.
    The fit loop itself is abstract: each family (and each model that does not
    follow either family's loop) implements its own fit().
    """

    def __init__(self, iter_count: int = 100,
                 positivity: bool = False,
                 x_0: np.ndarray | None = None,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 show_progress: bool = True) -> None:
        """
        Initialization of interface. Parameters influence fit.

        Parameters
        ----------
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 100.
        positivity : bool, optional
            Whether or not to enforce positivity.
            The default is False.
        x_0 : np.ndarray, (n,) or None, optional
            Prior guess for x. If passed, _update_x_x0 is called instead of
            _update_x every iteration of fit().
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
        """

        super().__init__(iter_count=iter_count,
                          generate_history=generate_history,
                          show_progress=show_progress)

        self._positivity = positivity
        # Only reshape when x_0 is actually provided -- np.array(None) is not None,
        # so unconditionally reshaping would make "if self._x_0 is not None" always
        # true, silently routing every fit() through the x0-aware methods even when
        # x_0 was never passed.
        self._x_0 = x_0 if x_0 is None else np.array(x_0).reshape(-1,1)
        self._iter_convergence = -1
        self._fit_iter = -1

        # store k value to check k-1 jumps (changes) between k consecutive iters
        self._flag_check_convergence = flag_check_convergence
        self._iter_check_history = convergence_limit_iter

        # Convergence is judged on the *cumulative* L1 movement of each quantity across the
        # check window, relative to its final value
        self._convergence_x_prev = None
        self._convergence_x_movement = 0.0
        self._convergence_omega_prev = None
        self._convergence_omega_movement = 0.0
        self._convergence_V_prev = None
        self._convergence_V_movement = 0.0
        self._allowed_deviance = 0.05
        self._allowed_deviance_norm_x = 0.01

        if self._flag_check_convergence:
            if self._iter_check_history > self._iter_count:
                raise ValueError("convergence_limit_iter must be lower or equal than self.iter_count")


    def _reset_convergence_state(self) -> None:
        """
        Reset convergence-tracking state so that a fit() call is judged only on its own
        iteration history, not on leftover values from a previous fit() call on this instance
        (relevant since the bilinear wrapper re-fits the same inner model every outer iteration).
        """

        self._iter_convergence = -1
        self._convergence_x_prev = None
        self._convergence_x_movement = 0.0
        self._convergence_omega_prev = None
        self._convergence_omega_movement = 0.0
        self._convergence_V_prev = None
        self._convergence_V_movement = 0.0


    def _convergence_hist(self) -> None:
        """
        Historization for convergence
        """

        # Default unimplemented - implemented in child classes


    def _convergence_check(self) -> None:
        """
        Check of convergence based on stored history
        """

        # Default unimplemented - implemented in child classes


    @abstractmethod
    def fit(self, y: np.ndarray, M: np.ndarray, MTM: np.ndarray | None = None,
            omega_hat: float | None = None, skip_standard_init: bool = False) -> Self:
        """
        Main loop of the algorithm. Implemented by each model family.

        Parameters
        ----------
        y : np.ndarray, (p,)
            measurements, assumed: y = Mx + epsilon.
        M : np.ndarray, (p,n)
            SRS matrix (matrix of linear system).
        MTM : np.ndarray, (n,n), optional
            Second moment of M. If None, calculated by M.T @ M.
            Used for bilinear model (second moment of M_tilde).
            The default is None.
        omega_hat : float, optional
            Input omega_hat. If None, calculated as 1/max(MTM).
            The default is None.
        skip_standard_init : bool, optional
            Whether or not to skip standard init. Used for bilinear model.
            The default is False.
        """

        raise NotImplementedError


    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Method used to predict using estimated mu_x and sigma_x.

        Parameters
        ----------
        M : np.ndarray, (p, n)
            SRS matrix to predict upon.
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
        mu_x, _, _ = self._fitted_values()
        predict = M @ (mu_x.reshape(-1,1))

        return predict.reshape(-1)



class LinearBayesianModel(BayesianModelUserInterface):
    """
    Class that implements the state shared by every linear Bayesian model.

    Holds the fitted moments (x_hat, xxT_hat, sigma_x_hat, omega_hat), the data
    (y, M, MTM) and the bilinear-model compatibility layer (_init_bilinear_prep,
    _fitted_values). The fit loop and the update equations are not defined here:
    they live in the model families (VBLinearBayesian, GibbsLinearBayesian) and
    in the models that do not follow either family (TrueReleaseModel).
    """

    def __init__(self, iter_count: int = 100,
                 positivity: bool = False,
                 x_0: np.ndarray | None = None,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 theta_0: float = 1e-10, rho_0: float = 1e-10,
                 show_progress: bool = True) -> None:
        """
        Initialization of the model.
        Mainly prior params are saved and modifications to fit.

        Parameters
        ----------
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 100.
        positivity : bool, optional
            Whether or not to enforce positivity.
            The default is False.
        x_0 : np.ndarray, (n,) or None, optional
            Prior guess for x. If passed, _update_x_x0 is called instead of
            _update_x every iteration of fit().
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
        theta_0 : float, optional
            Prior value for theta (used for omega).
            The default is 1e-10.
        rho_0 : float, optional
            Prior value for rho (used for omega).
            The default is 1e-10.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is True.
        """

        # Init the interface
        super().__init__(iter_count=iter_count,
                     positivity=positivity,
                     x_0=x_0,
                     generate_history = generate_history,
                     flag_check_convergence = flag_check_convergence,
                     convergence_limit_iter = convergence_limit_iter,
                     show_progress = show_progress)

        # Init basic model
        # Preparation of used moments for updates
        self.x_hat, self.xxT_hat, self.sigma_x_hat = None, None, None

        # Preparation of y,M (init in _init_update)
        self.y = None
        self.M = None
        # Number of measurements p and of source elements n (init in _init_update)
        self.p, self.n = None, None
        # Also prepare MTM and omega_hat for compatibility with bilinear
        self.MTM = None
        self.omega_hat = None

        # Prior values
        self.theta_0 = theta_0
        self.rho_0 = rho_0


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Init before update. Sets up variables before optimisation starts.
        Split from init as this requires y and M.

        Parameters
        ----------
        y : np.ndarray, (p,1)
            vector of measurements.
        M : np.ndarray, (p,n)
            SRS matrix of system.
        """

        self.y = y.copy()

        self.M = M.copy()
        self.MTM = M.T @ M

        self.p = self.M.shape[0]
        self.n = self.M.shape[1]

        self.omega_hat = 1/np.ndarray.max(self.MTM)

        # -1 so the loop's pre-increment
        # just so the first iter starts at 0
        self._fit_iter = -1


    def _init_bilinear_prep(self, M: np.ndarray, MTM: np.ndarray | None = None,
                            omega_hat: float | None = None) -> None:
        """
        Additional init part for bilinear model.
        To be fully compatible, model needs to take in matrix M, MTM and omega_hat.

        Parameters
        ----------
        M : np.ndarray, (p,n)
            SRS matrix (matrix of linear system).
        MTM : np.ndarray, (n,n), optional
            Second moment of M. If None, calculated by M.T @ M.
            The default is None.
        omega_hat : float, optional
            Input omega_hat. If None, calculated as inverse of max of second moment of M.
            The default is None.
        """

        self.M = M.copy()
        self.MTM = MTM
        if self.MTM is None:
            self.MTM = self.M.T @ self.M

        self.omega_hat = omega_hat
        if self.omega_hat is None:
            self.omega_hat = 1/np.ndarray.max(self.MTM)


    def _fitted_values(self) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Getter for fitted values: x_hat, sigma_x_hat, omega_hat

        Returns
        -------
        mu_x : np.ndarray, (n,)
            expected value of vector x.
        sigma_x : np.ndarray, (n,n)
            expected value of sigma_x.
        omega_hat : float
            scalar representing accuracy of model (Inverse variance of noise).
        """

        return self.x_hat.reshape(-1), self.sigma_x_hat, self.omega_hat


    def _init_history(self) -> None:
        """
        Init tracking of history for the model.
        """

        # Default implementation tracks: x_hat + omega_hat
        self.history = {"x_hat": [], "omega_hat": []}


    def _update_history(self) -> None:
        """
        Update history.
        """

        # Default implementation tracks: x_hat + omega_hat
        self.history["x_hat"].append(self.x_hat.reshape(-1))
        self.history["omega_hat"].append(self.omega_hat)


    def _convergence_check(self) -> None:
        """
        Check of convergence based on the cumulative movement of x_hat, omega_hat and
        diag(V_hat) across the check window, relative to their final (most recent) value.
        """

        converged_x = self._convergence_x_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_x_prev, 1)
        converged_omega = self._convergence_omega_movement <= self._allowed_deviance * abs(self._convergence_omega_prev)
        converged_V = self._convergence_V_movement <= self._allowed_deviance * np.mean(np.abs(self._convergence_V_prev))

        if not converged_x:
            warnings.warn("Not converged on sum of elements of x_hat. (Difference larger than 1%.)", ConvergenceWarning,stacklevel=3)
        if not converged_omega:
            warnings.warn("Not converged on omega_hat. (Difference larger than 5%.)", ConvergenceWarning,stacklevel=3)
        if not converged_V:
            warnings.warn("Not converged on V_hat. (Difference larger than 5%.)", ConvergenceWarning,stacklevel=3)
