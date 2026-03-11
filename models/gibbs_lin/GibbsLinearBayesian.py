import numpy as np
from models.GeneralModel import LinearBayesianModel

from scipy.optimize import lsq_linear, nnls


class GibbsLinearBayesian(LinearBayesianModel):
    """
    Class that implements basic Gibbs model.
    Main changes:
        - order of updates inside fit(),
        - prep for online mean for omega,
        - removal of correct_positivity_sigma,
        - update_x is responsible for positivity enforcement (changes distribution to sample from).

    Serves as a guide for use in custom models and provides basic updates.
    Also provides functions for calculating moments of truncated normal for x.
    """
    
    def __init__(self, iter_count=1100, warmup = 100,
                 positivity=False,
                 generate_history = False, seed = None,
                 theta_0 = 1e-10, rho_0 = 1e-10):
        """
        Initialization of the model.
        Mainly a priori params are saved and modifications to fit.

        Parameters
        ----------
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 1100.
        warmup: int, optional
            Number of iterations of fit-loop which will discard sample.
            The default is 100.
        positivity : bool, optional
            Whether or not to enforce positivity.
            The default is False.
        generate_history : bool, optional
            Whether or not to track history.
            The default is False.
        theta_0 : double, optional
            A priori value for c (used for omega).
            The default is 1e-10.
        rho_0 : double, optional
            A priori value for d (used for omega).
            The default is 1e-10.
        seed : int, optional.
            Seed to use inside samplers.
            The default is None (automatic seed).
        """
        
        # Init the basic structure of a model
        super().__init__(iter_count=iter_count,
                     positivity=positivity, correct_positivity_sigma=False,
                     generate_history = generate_history, theta_0 = theta_0, rho_0 = rho_0)
        
        # Save warmup
        self.warmup = warmup
        self.seed = seed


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
            The default is None.
        omega_hat : double, optional
            Input omega_hat. If None, calculated as inverse of max of second moment of M.
            The default is None.
        skip_standard_init : bool, optional
            Whether or not to skip standard init. Used for bilinear model.
            The default is False.
        """
        
        # Initialize model with data
        if not skip_standard_init:
            self.init_update(y.reshape(-1,1),M)
            
            # Reset aggregates of samples
            self.x_samples = []
            self.omega_samples = []
            
            # Set random seed if not None
            if self.seed is not None:
                np.random.seed(self.seed)
        else:
            # TODO dát staré parametry či nikoliv?
            self.x_hat, _, self.omega_hat = self.get_fitted_values()
            self.x_hat = self.x_hat.reshape(-1,1)
            
            # TODO spustit znova
            # Reset aggregates of samples
            self.x_samples = []
            self.omega_samples = []
        self.init_bilinear_prep(M, MTM=MTM, omega_hat = omega_hat)
        
        # Reset and initialize history
        if self._generate_history:
            self.init_history()
        
        
        # General update loop
        for iter_i in range(self._iter_count):
            # update omega
            # represents variance of noise
            self.update_omega()
            
            # update variance of x
            # examples: I, vI (scalar v), V (diagonal V) or LVLT (LVLT decomposition of covariance)
            self.update_V()
            self.update_L_psi()
            
            # update x (y = Mx), responsible for positivity enforcement
            self.update_x()
            
            # Save samples for needed distributions, but skip warmup samples
            if iter_i >= self.warmup:
                self.save_values()
            
            # Update history if history is set
            if self._generate_history:
                self.update_history()
        # For bilinear model, estimate second model
        mu_x, sigma_x, _ = self.get_fitted_values()
        self.xxT_hat = np.outer(mu_x, mu_x) + sigma_x
        
        # Set model as fitted
        if self._generate_history:
            self._history = self.history
        self._fitted = True
        
        return self


    def init_update(self, y, M):
        """
        Init before update. Sets up variables before optimization starts.
        Splitted from init as this requires y and M.
        
        For ridge: sets V_hat to corresponding v_0

        Parameters
        ----------
        y : np.array, (p,1)
            vector of measurements.
        M : np.array, (p,m)
            SRS matrix of system.
        """
        super().init_update(y,M)
        
        # set inital solution numerically
        if self._positivity:
            # non-negative LSQ
            self.x_hat = nnls(M,y.reshape(-1))[0].reshape(-1,1)
        else:
            # LSQ
            self.x_hat = lsq_linear(M,y.reshape(-1)).x.reshape(-1,1)


    def save_values(self):
        """
        Save resulting samples of current iteration of fit.
        As model returns x and omega, these values are saved.
        """
        
        self.omega_samples.append(self.omega_hat)
        self.x_samples.append(np.copy(self.x_hat.reshape(-1)))


    def get_fitted_values(self):
        """
        Getter for fitted values: x_hat, sigma_x_hat, omega_hat.
        Values are estimated unbiased (sample mean and sample cov with 1 ddof).

        Returns
        -------
        mu_x : np.array, (m,)
            expected value of vector x.
        sigma_x : np.array, (m,m)
            expected value of sigma_x.
        omega_hat : double
            scalar representing accuracy of model (Inverse variance of noise).
        """
        
        mu_x = np.mean(np.array(self.x_samples), axis=0)
        sigma_x = np.cov(np.array(self.x_samples), ddof=1, rowvar=False)
        omega = np.mean(self.omega_samples)
        
        return mu_x, sigma_x, omega


    def get_fitted_samples(self):
        """
        Getter for fitted values: x_samples, omega_samples

        Returns
        -------
        x_samples : list(np.array, (m,))
            estimated samples of vector x.
        omega_samples : list(double)
            estimated samples of omega.
        """
        
        return self.x_samples, self.omega_samples

