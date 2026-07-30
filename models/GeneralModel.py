from typing import Literal, Self

import numpy as np
import models.modelUtils as modelUtils
import warnings
from tqdm import tqdm

from models.ModelUserInterface import ModelUserInterface


class ConvergenceWarning(UserWarning):
    # Convergence warning
    pass


class BayesianModelUseInterface(ModelUserInterface):
    """
    Abstract class that contains the Bayesian-model programmer-interface.

    Extends ModelUserInterface with the VB/Gibbs-specific fit loop (moment updates
    for x, V, L/psi and omega, with optional positivity enforcement) and the
    posterior-covariance-based predict()/_fittedValues() contract.
    Implementation of updates during fit() is done in the models.
    """
    
    def __init__(self, iter_count: int = 100,
                 positivity: bool = False, correct_positivity_sigma: bool = True,
                 x_0: np.ndarray | None = None,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 show_progress: bool = False) -> None:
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
        correct_positivity_sigma : bool, optional
            Whether or not to correct positivity.
            The default is True.
        x_0 : np.array, (m,) or None, optional
            Initial guess for x. If passed, _update_x_x0 is called instead of
            _update_x every iteration of fit().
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
            Must be at maximum 1 lower than iter_count.
            The default is 20.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is False.
        """

        super().__init__(iter_count=iter_count,
                          generate_history=generate_history,
                          show_progress=show_progress)

        self._positivity = positivity
        self._correct_positivity_sigma = correct_positivity_sigma
        # Only reshape when x_0 is actually provided -- np.array(None) is not None,
        # so unconditionally reshaping would make "if self._x_0 is not None" always
        # true, silently routing every fit() through the x0-aware methods even when
        # x_0 was never passed.
        self._x_0 = x_0 if x_0 is None else np.array(x_0).reshape(-1,1)
        self._iter_convergence = -1
        self._fit_iter = -1

        # store k+1 value to check k iters
        self._flag_check_convergence = flag_check_convergence
        self._iter_check_history = convergence_limit_iter+1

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
                raise ValueError("convergence_limit_iter must be smaller than self.iter_count")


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

        pass


    def _convergence_check(self) -> None:
        """
        Check of convergence based on stored history
        """

        # Default unimplemented - implemented in child classes

        pass


    def fit(self, y: np.ndarray, M: np.ndarray, MTM: np.ndarray | None = None,
            omega_hat: float | None = None, skip_standard_init: bool = False) -> Self:
        """
        Main loop of the algorithm. Calls updates implemented in child classes.

        Parameters
        ----------
        y : np.array, (p,)
            measurements, assumed: y = Mx + epsilon.
        M : np.array, (p,m)
            SRS matrix (matrix of linear system).
        MTM : np.array, (m,m), optional
            Second moment of M. If None, calculated by M.T @ M.
            Used for bilinear model (second moment of M_tilde).
            The default is None.
        omega_hat : double, optional
            Input omega_hat. If None, calculated as inverse MTM.
            The default is None.
        skip_standard_init : bool, optional
            Whether or not to skip standard init. Used for bilinear model.
            The default is False.
        """
        
        # Initialize model with data
        if not skip_standard_init:
            self._init_update(y.reshape(-1,1),M)
        self._init_bilinear_prep(M, MTM=MTM, omega_hat = omega_hat)

        # Reset convergence-tracking state for this fit() call
        if self._flag_check_convergence:
            self._reset_convergence_state()

        # Reset and initialize history
        if self._generate_history:
            self._init_history()

        # General update loop
        for iter_i in tqdm(range(self._iter_count), disable=not self._show_progress, desc="Fitting"):
            # Cumulative iteration counter
            self._fit_iter += 1

            # update x (y = Mx). If an initial guess x_0 was passed, defer to the
            # x_0-aware update instead (see _update_x_x0 in child classes).
            if self._x_0 is not None:
                self._update_x_x0()
            else:
                self._update_x()

            # enforce positivity of x
            if self._positivity:
                self._enforce_positivity_x()
                if self._correct_positivity_sigma:
                    self._positivity_sigma_correction()

            # update variance of x
            # examples: I, vI (scalar v), V (diagonal V) or LVLT (LVLT decomposition of covariance)
            if self._x_0 is not None:
                self._update_V_x0()
            else:
                self._update_V()

            if self._x_0 is not None:
                self._update_L_psi_x0()
            else:
                self._update_L_psi()

            # update omega
            self._update_omega()
            
            # update history for convergence only
            if self._flag_check_convergence:
                # Check only near end (no need to waste space)
                if iter_i >= self._iter_count - self._iter_check_history:
                    self._convergence_hist()
            
            # Update history if history is set
            if self._generate_history:
                self._update_history()
        
        # Set model as fitted
        if self._generate_history:
            self._history = self.history
        self._fitted = True

        if self._flag_check_convergence:
            if self._iter_count >= self._iter_check_history:
                self._convergence_check()
            else:
                # Not enough iterations this call to fill the convergence-check window:
                # skip rather than compare against unset (None) history slots or silently
                # report convergence with no evidence for it.
                warnings.simplefilter("always", ConvergenceWarning)
                warnings.warn(
                    f"Skipping convergence check: iter_count ({self._iter_count}) is smaller than "
                    f"convergence_limit_iter + 1 ({self._iter_check_history}), so the check window "
                    "could not be filled this fit() call.",
                    ConvergenceWarning, stacklevel=2,
                )

        return self


    def predict(self, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Method used to predict using estimated mu_x and sigma_x.

        Parameters
        ----------
        M : np.array, (p, m)
            SRS matrix to predict upon.
            Matrix must match at least with m to the matrix model was fitted upon.

        Raises
        ------
        ValueError
            If model was not fitted.

        Returns
        -------
        y_hat : np.array, (p,)
            Prediction of y.
        y_std : np.array, (p,)
            Prediction of standard deviation.
            Plot uncertainty with (y_hat-y_std, y_hat+y_std).
        """
        
        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        mu_x, sigma_x, _ = self._fittedValues()
        predict = M @ (mu_x.reshape(-1,1))
        predict_conf_std = M @ np.sqrt(np.diag(sigma_x).reshape(-1,1))
        return predict.reshape(-1), predict_conf_std.reshape(-1)



class LinearBayesianModel(BayesianModelUseInterface):
    """
    Class that implements basic model.

    Serves as a guide for use in custom models and provides basic updates.
    Also provides functions for calculating moments of truncated normal for x.
    """
    
    def __init__(self, iter_count: int = 100,
                 positivity: bool = False, correct_positivity_sigma: bool = True,
                 x_0: np.ndarray | None = None,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 theta_0: float = 1e-10, rho_0: float = 1e-10,
                 covariance_clip_mode: Literal["warn", "silent", "off"] = "warn",
                 show_progress: bool = False) -> None:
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
        correct_positivity_sigma : bool, optional
            Whether or not to correct positivity. The default is True.
        x_0 : np.array, (m,) or None, optional
            Initial guess for x. If passed, _update_x_x0 is called instead of
            _update_x every iteration of fit().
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
            Must be at maximum 1 lower than iter_count.
            The default is 20.
        theta_0 : double, optional
            Prior value for theta (used for omega).
            The default is 1e-10.
        rho_0 : double, optional
            Prior value for rho (used for omega).
            The default is 1e-10.
        covariance_clip_mode : {"warn", "silent", "off"}, optional
            How to handle sigma_x_hat's diagonal coming back negative from an
            ill-conditioned _update_x inversion (mathematically impossible, but possible in
            floating point). "warn" floors it to a tiny positive value and raises a
            RuntimeWarning; "silent" floors it the same way without warning; "off" leaves
            sigma_x_hat untouched (restores the pre-clip behaviour).
            The default is "warn".
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is False.
        """

        # Init the interface
        super().__init__(iter_count=iter_count,
                     positivity=positivity, correct_positivity_sigma=correct_positivity_sigma,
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
        # Also prepare MTM and omega_hat for compatibility with bilinear
        self.MTM = None
        self.omega_hat = None

        # Prior values
        self.theta_0 = theta_0
        self.rho_0 = rho_0

        if covariance_clip_mode not in ("warn", "silent", "off"):
            raise ValueError(
                f"Unknown covariance_clip_mode '{covariance_clip_mode}'; expected one of "
                "'warn', 'silent', 'off'."
            )
        self._covariance_clip_mode = covariance_clip_mode


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Init before update. Sets up variables before optimization starts.
        Split from init as this requires y and M.

        Parameters
        ----------
        y : np.array, (p,1)
            vector of measurements.
        M : np.array, (p,m)
            SRS matrix of system.
        """

        self.y = y.copy()
        
        self.M = M.copy()
        self.MTM = M.T @ M
        
        self.p = self.M.shape[0]
        self.m = self.M.shape[1]

        self.omega_hat = 1/np.ndarray.max(self.MTM)

        # -1 so the loop's pre-increment (self._fit_iter += 1, see fit()) lands on 0 for
        # the very first update, matching the standalone iter_i=0..iter_count-1 numbering.
        # Only reset here (i.e. only when skip_standard_init=False), so _fit_iter keeps
        # accumulating across repeated fit() calls when used as an inner model (see fit()'s
        # skip_standard_init / _init_bilinear_prep, e.g. inside ElasticBilinearModel).
        self._fit_iter = -1


    def _init_bilinear_prep(self, M: np.ndarray, MTM: np.ndarray | None = None,
                            omega_hat: float | None = None) -> None:
        """
        Additional init part for bilinear model.
        To be fully compatible, model needs to take in matrix M, MTM and omega_hat.

        Parameters
        ----------
        M : np.array, (p,m)
            SRS matrix (matrix of linear system).
        MTM : np.array, (m,m), optional
            Second moment of M. If None, calculated by M.T @ M.
            The default is None.
        omega_hat : double, optional
            Input omega_hat. If None, calculated as inverse of max of second moment of M.
            The default is None.
        """
        
        self.M = M
        self.MTM = MTM
        if self.MTM is None:
            self.MTM = self.M.T @ self.M
        
        self.omega_hat = omega_hat
        if self.omega_hat is None:
            self.omega_hat = 1/np.ndarray.max(self.MTM)


    def _fittedValues(self) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Getter for fitted values: x_hat, sigma_x_hat, omega_hat

        Returns
        -------
        mu_x : np.array, (m,)
            expected value of vector x.
        sigma_x : np.array, (m,m)
            expected value of sigma_x.
        omega_hat : double
            scalar representing accuracy of model (Inverse variance of noise).
        """

        return self.x_hat.reshape(-1), self.sigma_x_hat, self.omega_hat


    def _update_x(self) -> None:
        """
        Method that updates x
        """

        # Default unimplemented - implemented in child classes
        pass


    def _enforce_positivity_x(self) -> None:
        """
        Enforce positivity on x_hat using truncated normal [0,+inf)
        """
        
        # Save sigma_x_hat in case of positivity correction
        self.sigma_x_hat_prep = self.sigma_x_hat
        
        # Translate to moments of truncated normal [0,+inf]
        pos_x_hat, pos_xxT_hat_est = modelUtils.normalToPositive(self.x_hat.reshape(-1), np.diag(self.sigma_x_hat))
        
        # Reshape results
        self.x_hat = pos_x_hat.reshape(-1,1)
        self.sigma_x_hat = pos_xxT_hat_est.reshape(-1,1) - self.x_hat**2
        self.sigma_x_hat = np.diag(self.sigma_x_hat.reshape(-1))
        
        # Calculate second moment
        self.xxT_hat = np.outer(self.x_hat,self.x_hat) + self.sigma_x_hat


    def _positivity_sigma_correction(self) -> None:
        """
        Correct for sigma in positivity estimation
        """

        self.xxT_hat = modelUtils.positivity_sigma_correction(self.x_hat, self.sigma_x_hat, self.sigma_x_hat_prep)


    def _update_V(self) -> None:
        """
        Method that updates V

        Note: in articles marked as Upsilon.
        """

        # Does nothing - keeps V as identity
        return


    def _update_L_psi(self) -> None:
        """
        Method that updates L and psi
        """

        # Does nothing - keeps L as identitiy
        return


    def _update_omega(self) -> None:
        """
        Method that updates omega
        """

        # Default unimplemented - implemented in child classes
        pass


    def _update_x_x0(self) -> None:
        """
        Method that updates x, using the passed initial guess x_0.
        """

        # TODO: implement x_0-aware update of x
        # Default unimplemented - implemented in child classes
        pass


    def _update_V_x0(self) -> None:
        """
        Method that updates V, using the passed initial guess x_0.
        """

        # TODO: implement x_0-aware update of V
        # Default unimplemented - implemented in child classes
        pass


    def _update_L_psi_x0(self) -> None:
        """
        Method that updates L and psi, using the passed initial guess x_0.
        """

        # TODO: implement x_0-aware update of L and psi
        # Default unimplemented - implemented in child classes
        pass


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


    def _convergence_hist(self) -> None:
        """
        Historization for convergence.

        Accumulates the L1 movement of x_hat, omega_hat and diag(V_hat) between consecutive
        iterations of the check window instead of storing every snapshot. This keeps memory
        use independent of convergence_limit_iter, and (unlike comparing aggregate norms
        snapshot-to-snapshot) still detects components that trade places with each other
        without changing an aggregate sum/mean.
        """
        self._iter_convergence = (self._iter_convergence + 1) % self._iter_check_history

        x_now = self.x_hat.reshape(-1)
        if self._convergence_x_prev is not None:
            self._convergence_x_movement += np.linalg.norm(x_now - self._convergence_x_prev, 1)
        self._convergence_x_prev = x_now.copy()

        omega_now = self.omega_hat
        if self._convergence_omega_prev is not None:
            self._convergence_omega_movement += abs(omega_now - self._convergence_omega_prev)
        self._convergence_omega_prev = omega_now

        # V_hat tracks per-component uncertainty (precision); individual components -- e.g.
        # ones corresponding to pruned/near-zero sources -- can stay noisy/volatile even once
        # the model has otherwise converged, so V's movement is judged on the *average*
        # per-component change rather than the summed (worst-case-sensitive) change used for
        # x_hat/Hh/Hv/Ht above.
        V_now = np.diag(self.V_hat)
        if self._convergence_V_prev is not None:
            self._convergence_V_movement += np.mean(np.abs(V_now - self._convergence_V_prev))
        self._convergence_V_prev = V_now.copy()


    def _convergence_check(self) -> None:
        """
        Check of convergence based on the cumulative movement of x_hat, omega_hat and
        diag(V_hat) across the check window, relative to their final (most recent) value.
        """

        converged_x = self._convergence_x_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_x_prev, 1)
        converged_omega = self._convergence_omega_movement <= self._allowed_deviance * abs(self._convergence_omega_prev)
        converged_V = self._convergence_V_movement <= self._allowed_deviance * np.mean(np.abs(self._convergence_V_prev))

        # To force visibilty of warning
        warnings.simplefilter("always", ConvergenceWarning)

        if not converged_x:
            warnings.warn("Not converged on sum of elements of x_hat. " "(Difference larger than 1%.)", ConvergenceWarning,stacklevel=3)
        if not converged_omega:
            warnings.warn("Not converged on omega_hat. " "(Difference larger than 5%.)", ConvergenceWarning,stacklevel=3)
        if not converged_V:
            warnings.warn("Not converged on V_hat. " "(Difference larger than 5%.)", ConvergenceWarning,stacklevel=3)


    def _update_custom(self) -> None:
        """
        Additional custom updates can be inserted here.
        This method can be used by custom models for custom updates.
        """
        
        return

