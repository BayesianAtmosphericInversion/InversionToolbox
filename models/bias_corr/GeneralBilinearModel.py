from typing import Self

import numpy as np
import warnings
from models.GeneralModel import BayesianModelUseInterface, ConvergenceWarning


class BilinearModelUserInterface:
    """
    Abstract class that contains a general programmer-interface.
    
    Implements methods for using a model (init, fit, predict and a getter for fitted values and history).
    
    model_inner is assumed to contain x_hat, sigma_x_hat, xxT_hat and omega_hat
    """
    
    def __init__(self, model_inner: BayesianModelUseInterface,
                 iter_count: int = 100, reduced_iter_count_IM: int | None = 10,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 correct_positivity_sigma: bool = False, print_progress: int = 0,
                 reduced_warmup_IM: int | None = None) -> None:
        """
        Initialization of interface. Parameters influence fit.

        Parameters
        ----------
        model_inner : child of BayesianModelUseInterface
            model used in fit method.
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
            Must be at maximum 1 lower than iter_count.
            The default is 20.
        correct_positivity_sigma : bool, optional
            Whether or not to correct positivity.
            The default is True.
        print_progress : int, optional
            Whether or not to print each print_progress-iterations.
            The default is 0.
        reduced_warmup_IM : None/int, optional
            None = does no reduction (compatible with models without warmup).
            int = sets value of warmup in model_inner to the value passed (after first iteration).
            Set this parameter to non-None value only for Gibbs inner model.
            The default is None.
        """
        
        self.model_inner = model_inner
        self._fitted = False
        self._correct_positivity_sigma = correct_positivity_sigma
        self._iter_count = iter_count
        self._reduced_iter_count = reduced_iter_count_IM
        self._reduced_warmup_IM = reduced_warmup_IM
        self._print_progress = print_progress
        
        self._generate_history = generate_history
        self._history = None

        self._iter_convergence = -1
        self._flag_check_convergence = flag_check_convergence
        self._iter_check_history = convergence_limit_iter + 1

        # Convergence is judged on the *cumulative* L1 movement of each quantity across the
        # check window, relative to its final value -- not on an aggregate (sum) snapshot
        # taken at each iteration. An aggregate can stay constant while mass keeps shifting
        # between components, which would hide real non-convergence. Only the previous
        # value and a running movement sum are kept, so memory use is O(m) instead of
        # O(m * convergence_limit_iter).
        self._convergence_x_prev = None
        self._convergence_x_movement = 0.0
        self._convergence_Hh_prev = None
        self._convergence_Hh_movement = 0.0
        self._convergence_Hv_prev = None
        self._convergence_Hv_movement = 0.0
        self._convergence_Ht_prev = None
        self._convergence_Ht_movement = 0.0
        self._convergence_omega_prev = None
        self._convergence_omega_movement = 0.0
        self._allowed_deviance = 0.05
        self._allowed_deviance_norm_x = 0.01

        if self._flag_check_convergence:
            if self._iter_check_history > self._iter_count:
                raise ValueError("convergence_limit_iter must be smaller than self.iter_count")


    def _reset_convergence_state(self) -> None:
        """
        Reset convergence-tracking state so that a fit() call is judged only on its own
        iteration history, not on leftover values from a previous fit() call on this instance.
        """

        self._iter_convergence = -1
        self._convergence_x_prev = None
        self._convergence_x_movement = 0.0
        self._convergence_Hh_prev = None
        self._convergence_Hh_movement = 0.0
        self._convergence_Hv_prev = None
        self._convergence_Hv_movement = 0.0
        self._convergence_Ht_prev = None
        self._convergence_Ht_movement = 0.0
        self._convergence_omega_prev = None
        self._convergence_omega_movement = 0.0


    def _fitBiasCorr(self) -> None:
        """
        Main function of fit. Does bias correction itself.
        Default unimplemented, implemented in child class
        """

        pass


    def _init_update(self, y: np.ndarray, M: np.ndarray, Mh: np.ndarray, Mv: np.ndarray, Mt: np.ndarray) -> None:
        """
        Init before update. Sets up variables before optimization starts.
        Splitted from init as this requires y and all M matricies.

        Parameters
        ----------
        y : np.array, (p,1)
            vector of measurements.
        M : np.array, (p,m)
            SRS matrix of system.
        Mh : np.array, (p,m)
            Horizontal SRS matrix of system.
        Mv : np.array, (p,m)
            Vertical SRS matrix of system.
        Mt : np.array, (p,m)
            Time SRS matrix of system.
        """
        
        self.omega_hat = None
        self.x_hat, self.sigma_x_hat, self.omega_hat, self.xxT_hat = None, None, None, None
        
        # Save Ms
        self.M, self.Mh, self.Mv, self.Mt = M, Mh, Mv, Mt
        self.p = self.M.shape[0]
        self.m = self.M.shape[1]
        
        # Init M_tilde
        self.M_tilde = self.M.copy()
        self.MTM_tilde = self.M_tilde.T @ self.M_tilde
        
        # Save y
        self.y = y.reshape(-1,1)


    def fit(self, y: np.ndarray, M: np.ndarray, Mh: np.ndarray, Mv: np.ndarray, Mt: np.ndarray, **init_kwargs) -> Self:
        """
        Fit model on data.

        Parameters
        ----------
        y : np.array, (m,)
            Vector of measurements.
        M : np.array, (p,m)
            Data SRS matrix.
        Mh : np.array, (p,m)
            Horizontal SRS matrix.
        Mv : np.array, (p,m)
            Vertical SRS matrix.
        Mt : np.array, (p,m)
            Time SRS matrix.

        Returns
        -------
        self
        """
        
        # Initialize bias corr
        self._init_update(y, M, Mh, Mv, Mt, **init_kwargs)

        # Reset convergence-tracking state for this fit() call
        if self._flag_check_convergence:
            self._reset_convergence_state()

        # Init history
        if self._generate_history:
            self._init_history()
        
        # Initialize the inner model in the first iteration
        skip_init = False
        
        # General update loop
        for iter_i in range(self._iter_count):
            # Fit inner model (linear)
            self.model_inner = self.model_inner.fit(y, self.M_tilde, MTM = self.MTM_tilde, omega_hat = self.omega_hat, skip_standard_init = skip_init)

            # Get values for bias correction
            self.x_hat, self.sigma_x_hat, self.omega_hat = self.model_inner.getFittedValues()
            self.xxT_hat = self.model_inner.xxT_hat
            
            self.x_hat = self.x_hat.reshape(-1,1)
            
            # Reduce iter count of the inner model
            if self._reduced_iter_count is not None:
                self.model_inner._iter_count = self._reduced_iter_count
            
            # Reduce warmup of the inner model
            if self._reduced_warmup_IM is not None:
                self.model_inner.warmup = self._reduced_warmup_IM
            
            # Fit bias correction
            self._fitBiasCorr()
            
            if self._print_progress != 0:
                if iter_i % self._print_progress == 0:
                    print(f"Finished {iter_i + 1}. iter")
            
            # Do not re-initialize model for the next iteration
            skip_init = True

            # update history for convergence only
            if self._flag_check_convergence:
                # Check only near end (no need to waste space)
                if iter_i >= self._iter_count - self._iter_check_history:
                    self._convergence_hist()
            
            # Update history if history is set
            if self._generate_history:
                self._update_history()
        
        # Mark model as fitted and save history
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


    def _fittedValues(self) -> tuple[np.ndarray, np.ndarray, float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Getter for fitted values: x_hat, sigma_x_hat, omega_hat, bias_corr

        Returns
        -------
        mu_x : np.array, (p,)
            expected value of vector x.
        sigma_x : np.array, (p,p)
            expected value of sigma_x.
        omega_hat : double
            scalar representing accuracy of model (Inverse variance of noise).
        bias_corr : tuple (np.array, (p,p))
            touple of 3 diagonal bias correction matricies (Hh, Hv, Ht).
        """
        
        return self.x_hat.reshape(-1), self.sigma_x_hat, self.omega_hat, self.bias_corr


    def getFittedValues(self) -> tuple[np.ndarray, np.ndarray, float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Method for retriving standard values.

        Raises
        ------
        ValueError
            If model is not fitted, results in an error.

        Returns
        -------
        mu_x : np.array, (p,)
            expected value of vector x.
        sigma_x : np.array, (p,p)
            expected value of sigma_x.
        omega_hat : double
            scalar representing accuracy of model (Inverse variance of noise).
        bias_corr : tuple (np.array, (p,p))
            touple of 3 diagonal bias correction matricies (Hh, Hv, Ht).
        """
        
        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        x_hat, sigma_x_hat, omega_hat, bias_corr = self._fittedValues()
        return x_hat, sigma_x_hat, omega_hat, bias_corr


    def getHistory(self) -> dict:
        if not self._generate_history:
            raise ValueError("Model needs to be fitted with generate_history=True to be able to draw from history")
        if not self._fitted:
            raise ValueError("Model needs to be fitted to access history")
        return self._history


    def predict(self, M: np.ndarray, Mh: np.ndarray, Mv: np.ndarray, Mt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Method used to predict using estimated mu_x and sigma_x.

        Parameters
        ----------
        M : np.array, (p, m)
            SRS matrix to predict upon.
            Matrix must match shape with fitted M.
        Mh : np.array, (p,m)
            Horizontal SRS matrix.
            Matrix must match shape with fitted M.
        Mv : np.array, (p,m)
            Vertical SRS matrix.
            Matrix must match shape with fitted M.
        Mt : np.array, (p,m)
            Time SRS matrix.
            Matrix must match shape with fitted M.

        Raises
        ------
        ValueError
            If model was not fitted.

        Returns
        -------
        y_hat : np.array, (m,)
            Prediction of y.
        y_std : np.array, (m,)
            Prediction of standard deviation.
            Plot uncertainty with (y_hat-y_std, y_hat+y_std).
        """
        
        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        mu_x, sigma_x, _, bias_corr = self._fittedValues()
        Mtilde = M + bias_corr[0] @ Mh + bias_corr[1] @ Mv + bias_corr[2] @ Mt
        predict = Mtilde @ (mu_x.reshape(-1,1))
        predict_conf_std = Mtilde @ np.sqrt(np.diag(sigma_x).reshape(-1,1))
        return predict.reshape(-1), predict_conf_std.reshape(-1)


    def _convergence_hist(self) -> None:
        """
        Historization for convergence.

        Accumulates the L1 movement of x_hat, omega_hat and the Hh/Hv/Ht bias-correction
        vectors between consecutive iterations of the check window, instead of storing
        every snapshot -- see LinearBayesianModel._convergence_hist (models/GeneralModel.py)
        for why this matters: an aggregate sum/norm can stay constant while the correction
        keeps shifting between measurements, which would hide real non-convergence.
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

        Hh_now = self.hh_hat.reshape(-1)
        if self._convergence_Hh_prev is not None:
            self._convergence_Hh_movement += np.linalg.norm(Hh_now - self._convergence_Hh_prev, 1)
        self._convergence_Hh_prev = Hh_now.copy()

        Hv_now = self.hv_hat.reshape(-1)
        if self._convergence_Hv_prev is not None:
            self._convergence_Hv_movement += np.linalg.norm(Hv_now - self._convergence_Hv_prev, 1)
        self._convergence_Hv_prev = Hv_now.copy()

        Ht_now = self.ht_hat.reshape(-1)
        if self._convergence_Ht_prev is not None:
            self._convergence_Ht_movement += np.linalg.norm(Ht_now - self._convergence_Ht_prev, 1)
        self._convergence_Ht_prev = Ht_now.copy()


    def _convergence_check(self) -> None:
        """
        Check of convergence based on the cumulative movement of x_hat, omega_hat and the
        Hh/Hv/Ht bias-correction vectors across the check window, relative to their final
        (most recent) value.
        """

        converged_x = self._convergence_x_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_x_prev, 1)
        converged_omega = self._convergence_omega_movement <= self._allowed_deviance * abs(self._convergence_omega_prev)
        converged_Hh = self._convergence_Hh_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_Hh_prev, 1)
        converged_Hv = self._convergence_Hv_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_Hv_prev, 1)
        converged_Ht = self._convergence_Ht_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_Ht_prev, 1)

        # To force visibilty of warning
        warnings.simplefilter("always", ConvergenceWarning)

        if not converged_x:
            warnings.warn("Not converged on sum of elements of x_hat. " "(Difference larger than 1%.)", ConvergenceWarning,stacklevel=3)
        if not converged_omega:
            warnings.warn("Not converged on omega_hat. " "(Difference larger than 5%.)", ConvergenceWarning,stacklevel=3)
        if not converged_Hh:
            warnings.warn("Not converged on sum of elements of Hh_hat. " "(Difference larger than 1%.)", ConvergenceWarning,stacklevel=3)
        if not converged_Hv:
            warnings.warn("Not converged on sum of elements of Hv_hat. " "(Difference larger than 1%.)", ConvergenceWarning,stacklevel=3)
        if not converged_Ht:
            warnings.warn("Not converged on sum of elements of Ht_hat. " "(Difference larger than 1%.)", ConvergenceWarning,stacklevel=3)

