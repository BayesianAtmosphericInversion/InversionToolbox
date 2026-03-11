import numpy as np
import models.modelUtils as modelUtils


# TODO warning pokud nezkonverguje
# - omega_hat se "mění" nějaká procenta
# - mění se celková emise
# - V
# vše relativní (samozřejmě relativní vůči daným parametrům)
# s parametrem k (konvergence_check_durration), threshold?


class BayesianModelUseInterface:
    """
    Abstract class that contains a general programmer-interface.
    
    Implements methods for using a model (init, fit, predict and a getter for fitted values and history).
    Implementation of updates during fit() is done in the models.
    """
    
    def __init__(self, iter_count=100,
                 positivity=False, correct_positivity_sigma=True,
                 generate_history = False):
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
        generate_history : bool, optional
            Whether or not to track history.
            The default is False.
        """
        
        self._fitted = False
        self._positivity = positivity
        self._correct_positivity_sigma = correct_positivity_sigma
        self._iter_count = iter_count
        
        self._generate_history = generate_history
        self._history = None


    def fit(self, y, M, MTM = None, omega_hat = None, skip_standard_init = False):
        """
        Main loop of the algorithm. Calls updates implemented in child classes.

        Parameters
        ----------
        y : np.array, (p,)
            measurements, assumed: y = Mx + epsilon.
        M : np.array, (p,m)
            SRS matrix (matrix of linear system).
        MTM : np.array, (p,m), optional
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
            self.init_update(y.reshape(-1,1),M)
        self.init_bilinear_prep(M, MTM=MTM, omega_hat = omega_hat)
        
        # Reset and initialize history
        if self._generate_history:
            self.init_history()
        
        # General update loop
        for iter_i in range(self._iter_count):
            # update x (y = Mx)
            self.update_x()
            
            # enforce positivity of x
            if self._positivity:
                self.enforce_positivity_x()
                if self._correct_positivity_sigma:
                    self.positivity_sigma_correction()
            
            # update variance of x
            # examples: I, vI (scalar v), V (diagonal V) or LVLT (LVLT decomposition of covariance)
            self.update_V()
            self.update_L_psi()
            
            # update omega
            # represents variance of noise
            self.update_omega()
            
            # Update history if history is set
            if self._generate_history:
                self.update_history()
        
        # Set model as fitted
        if self._generate_history:
            self._history = self.history
        self._fitted = True
        
        return self


    def fittedValues(self):
        """
        Method for retriving standard values.

        Raises
        ------
        ValueError
            If model is not fitted, results in an error.

        Returns
        -------
        mu_x : np.array, (m,)
            expected value of vector x.
        sigma_x : np.array, (m,)
            expected value of sigma_x.
        omega_hat : double
            scalar representing accuracy of model (Inverse variance of noise).
        """
        
        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        mu_x, sigma_x, omega_hat = self.get_fitted_values()
        return mu_x, sigma_x, omega_hat


    def getHistory(self):
        """
        Method for retriving history.

        Raises
        ------
        ValueError
            If model was not fitted or was fitted without history generation.

        Returns
        -------
        history : dict
            dictionary containing lists as definied in history init and update.
        """
        
        if not self._generate_history:
            raise ValueError("Model needs to be fitted with generate_history=True to be able to draw from history")
        if not self._fitted:
            raise ValueError("Model needs to be fitted to access history")
        return self._history


    def predict(self, M):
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
        y_hat : np.array, (m,)
            Prediction of y.
        y_std : np.array, (m,)
            Prediction of standard deviation.
            Plot uncertainty with (y_hat-y_std, y_hat+y_std).
        """
        
        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        mu_x, sigma_x, _ = self.get_fitted_values()
        predict = M @ (mu_x.reshape(-1,1))
        predict_conf_std = M @ np.sqrt(np.diag(sigma_x).reshape(-1,1))
        return predict.reshape(-1), predict_conf_std.reshape(-1)



class LinearBayesianModel(BayesianModelUseInterface):
    """
    Class that implements basic model.

    Serves as a guide for use in custom models and provides basic updates.
    Also provides functions for calculating moments of truncated normal for x.
    """
    
    def __init__(self, iter_count=100,
                 positivity=False, correct_positivity_sigma=True,
                 generate_history = False, theta_0 = 1e-10, rho_0 = 1e-10):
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
        generate_history : bool, optional
            Whether or not to track history.
            The default is False.
        theta_0 : double, optional
            Prior value for theta (used for omega).
            The default is 1e-10.
        rho_0 : double, optional
            Prior value for rho (used for omega).
            The default is 1e-10.
        """
        
        # Init the interface
        super().__init__(iter_count=iter_count,
                     positivity=positivity, correct_positivity_sigma=correct_positivity_sigma,
                     generate_history = generate_history)
        
        # Init basic model
        # Preparation of used moments for updates
        self.x_hat, self.xxT_hat, self.sigma_x_hat = None, None, None
        self.omega_hat = None
        
        # Preparation of y,M (init in init_update)
        self.y = None
        self.M = None
        # Also prepare MTM and omega_hat for compatibility with bilinear
        self.MTM = None
        self.omega_hat = None
        
        # Prior values
        self.theta_0 = theta_0
        self.rho_0 = rho_0


    def init_update(self, y, M):
        """
        Init before update. Sets up variables before optimization starts.
        Splitted from init as this requires y and M.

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


    def init_bilinear_prep(self, M, MTM = None, omega_hat = None):
        """
        Additional init part for bilinear model.
        To be fully compatible, model needs to take in matrix M, MTM and omega_hat.

        Parameters
        ----------
        M : np.array, (p,m)
            SRS matrix (matrix of linear system).
        MTM : np.array, (p,m), optional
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


    def get_fitted_values(self):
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


    def update_x(self):
        """
        Method that updates x
        """
        
        # Default unimplemented - implemented in child classes
        pass


    def enforce_positivity_x(self):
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


    def positivity_sigma_correction(self):
        """
        Correct for sigma in positivity estimation
        """
        
        self.xxT_hat = modelUtils.positivity_sigma_correction(self.x_hat, self.sigma_x_hat, self.sigma_x_hat_prep)


    def update_V(self):
        """
        Method that updates V
        
        Note: in articles marked as Upsilon.
        """
        
        # Does nothing - keeps V as identity
        return


    def update_L_psi(self):
        """
        Method that updates L and psi
        """
        
        # Does nothing - keeps L as identitiy
        return


    def update_omega(self):
        """
        Method that updates omega_hat
        """
        
        # Default unimplemented - implemented in child classes
        pass


    def init_history(self):
        """
        Init tracking of history for the model.
        """
        
        # Default implementation tracks: x_hat + omega_hat
        self.history = {"x_hat": [], "omega_hat": []}


    def update_history(self):
        """
        Update history.
        """
        
        # Default implementation tracks: x_hat + omega_hat
        self.history["x_hat"].append(self.x_hat.reshape(-1))
        self.history["omega_hat"].append(self.omega_hat) 


    def update_custom(self):
        """
        Additional custom updates can be inserted here.
        This method can be used by custom models for custom updates.
        """
        
        return
