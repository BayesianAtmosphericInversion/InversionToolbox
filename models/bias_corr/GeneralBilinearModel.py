import numpy as np
import warnings
from models.GeneralModel import ConvergenceWarning


class BilinearModelUserInterface:
    """
    Abstract class that contains a general programmer-interface.
    
    Implements methods for using a model (init, fit, predict and a getter for fitted values and history).
    
    model_inner is assumed to contain x_hat, sigma_x_hat, xxT_hat and omega_hat
    """
    
    def __init__(self, model_inner,
                 iter_count=100, reduced_iter_count_IM = 10,
                 generate_history = True,
                 flag_check_convergence = True, convergence_limit_iter = 20,
                 correct_positivity_sigma=False, print_progress = 0,
                 reduced_warmup_IM = None):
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
        self._convergence_x = [None] * self._iter_check_history
        self._convergence_Hh = [None] * self._iter_check_history
        self._convergence_Hv = [None] * self._iter_check_history
        self._convergence_Ht = [None] * self._iter_check_history
        self._convergence_omega = [None] * self._iter_check_history
        self._allowed_deviance = 0.05
        self._allowed_deviance_norm_x = 0.01

        if self._flag_check_convergence:
            if self._iter_check_history > self._iter_count:
                raise ValueError("convergence_limit_iter must be smaller than self.iter_count")


    def _fitBiasCorr(self):
        """
        Main function of fit. Does bias correction itself.
        Default unimplemented, implemented in child class
        """
        
        pass


    def init_update(self, y, M, Mh, Mv, Mt):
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


    def fit(self, y, M, Mh, Mv, Mt, **init_kwargs): 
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
        self.init_update(y, M, Mh, Mv, Mt, **init_kwargs)
        
        # Init history
        if self._generate_history:
            self.init_history()
        
        # Initialize the inner model in the first iteration
        skip_init = False
        
        # General update loop
        for iter_i in range(self._iter_count):
            # Fit inner model (linear)
            self.model_inner = self.model_inner.fit(y, self.M_tilde, MTM = self.MTM_tilde, omega_hat = self.omega_hat, skip_standard_init = skip_init)
            print("Inner model fitted! With omega: ", self.model_inner.omega_hat)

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
                    self.convergence_hist()
            
            # Update history if history is set
            if self._generate_history:
                self.update_history()
        
        # Mark model as fitted and save history
        if self._generate_history:
            self._history = self.history
        self._fitted = True
        
        if self._flag_check_convergence:
            self.convergence_check()
        
        return self


    def _fittedValues(self):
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


    def getFittedValues(self):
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


    def getHistory(self):
        if not self._generate_history:
            raise ValueError("Model needs to be fitted with generate_history=True to be able to draw from history")
        if not self._fitted:
            raise ValueError("Model needs to be fitted to access history")
        return self._history


    def predict(self, M, Mh, Mv, Mt):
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


    def convergence_hist(self):
        """
        Historization for convergence
        """
        
        self._iter_convergence = (self._iter_convergence + 1) % self._iter_check_history

        self._convergence_x[self._iter_convergence] = np.linalg.norm(self.x_hat, 1)
        self._convergence_omega[self._iter_convergence] = self.omega_hat

        self._convergence_Hh[self._iter_convergence] = np.linalg.norm(self.hh_hat, 1)
        self._convergence_Hv[self._iter_convergence] = np.linalg.norm(self.hv_hat, 1)
        self._convergence_Ht[self._iter_convergence] = np.linalg.norm(self.ht_hat, 1)


    def convergence_check(self):
        """
        Check of convergence based on stored history
        """
        
        converged_x = True
        converged_omega = True

        converged_Hh = True
        converged_Hv = True
        converged_Ht = True
        
        for i in range(1,self._iter_check_history):
            true_index = (i+self._iter_convergence)%self._iter_check_history
            
            # Check norm_1(x)
            valRelative = self._convergence_x[true_index]/self._convergence_x[self._iter_convergence]
            if valRelative > 1:
                valRelative = 1/valRelative
            if 1-valRelative > self._allowed_deviance_norm_x:
                converged_x = False
            
            # Check omega_hat
            valRelative = self._convergence_omega[true_index]/self._convergence_omega[self._iter_convergence]
            if valRelative > 1:
                valRelative = 1/valRelative
            if 1-valRelative > self._allowed_deviance:
                converged_omega = False
                
            # Check Hh/Hv/Ht
            valRelative = self._convergence_Hh[true_index]/self._convergence_Hh[self._iter_convergence]
            if valRelative > 1:
                valRelative = 1/valRelative
            if 1-valRelative > self._allowed_deviance_norm_x:
                converged_Hh = False
            # Hv
            valRelative = self._convergence_Hv[true_index]/self._convergence_Hv[self._iter_convergence]
            if valRelative > 1:
                valRelative = 1/valRelative
            if 1-valRelative > self._allowed_deviance_norm_x:
                converged_Hv = False
            # Ht
            valRelative = self._convergence_Ht[true_index]/self._convergence_Ht[self._iter_convergence]
            if valRelative > 1:
                valRelative = 1/valRelative
            if 1-valRelative > self._allowed_deviance_norm_x:
                converged_Ht = False
            
        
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

