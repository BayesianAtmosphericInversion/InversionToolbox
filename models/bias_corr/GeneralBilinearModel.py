import numpy as np


class BilinearModelUserInterface:
    """
    Abstract class that contains a general programmer-interface.
    
    Implements methods for using a model (init, fit, predict and a getter for fitted values and history).
    
    model_inner is assumed to contain x_hat, sigma_x_hat, xxT_hat and omega_hat
    """
    
    def __init__(self, model_inner,
                 iter_count=100, reduced_iter_count_IM = 10,
                 generate_history = False, correct_positivity_sigma=False, print_progress = 0):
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
            The default is False.
        correct_positivity_sigma : bool, optional
            Whether or not to correct positivity.
            The default is True.
        print_progress : int, optional
            Whether or not to print each print_progress-iterations.
            The default is 0.
        """
        
        self.model_inner = model_inner
        self._fitted = False
        self._correct_positivity_sigma = correct_positivity_sigma
        self._iter_count = iter_count
        self._reducediter_count = reduced_iter_count_IM
        self._print_progress = print_progress
        
        self._generate_history = generate_history
        self._history = None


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


    def fit(self, y, M, Mh, Mv, Mt):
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
        self.init_update(y, M, Mh, Mv, Mt)
        
        # Init history
        if self._generate_history:
            self.init_history()
        
        # Initialize the inner model in the first iteration
        skip_init = False
        
        # General update loop
        for iter_i in range(self._iter_count):
            # Fit inner model (linear)
            self.model_inner = self.model_inner.fit(y, self.M_tilde, MTM = self.MTM_tilde, omega_hat = self.omega_hat, skip_standard_init = skip_init)
            
            # Get values for bias correction
            self.x_hat, self.sigma_x_hat, self.omega_hat = self.model_inner.fittedValues()
            self.xxT_hat = self.model_inner.xxT_hat
            
            self.x_hat = self.x_hat.reshape(-1,1)
            
            # Reduce iter count of the inner model
            if self._reducediter_count is not None:
                self.model_inner._iter_count = self._reducediter_count
            
            # Fit bias correction
            self._fitBiasCorr()
            
            if self._print_progress != 0:
                if iter_i % self._print_progress == 0:
                    print(f"Finished {iter_i + 1}. iter")
            
            # Do not re-initialize model for the next iteration
            skip_init = True
            
            # Update history if history is set
            if self._generate_history:
                self.update_history()
        
        # Mark model as fitted and save history
        if self._generate_history:
            self._history = self.history
        self._fitted = True
        
        return self


    def get_fitted_values(self):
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


    def fittedValues(self):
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
        x_hat, sigma_x_hat, omega_hat, bias_corr = self.get_fitted_values()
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
        mu_x, sigma_x, _, bias_corr = self.get_fitted_values()
        Mtilde = M + bias_corr[0] @ Mh + bias_corr[1] @ Mv + bias_corr[2] @ Mt
        predict = Mtilde @ (mu_x.reshape(-1,1))
        predict_conf_std = Mtilde @ np.sqrt(np.diag(sigma_x).reshape(-1,1))
        return predict.reshape(-1), predict_conf_std.reshape(-1)

