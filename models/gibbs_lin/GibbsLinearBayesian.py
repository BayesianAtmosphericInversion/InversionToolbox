import numpy as np
from models.GeneralModel import LinearBayesianModel, ConvergenceWarning
import warnings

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
                 generate_history = True,
                 flag_check_convergence = True, convergence_limit_iter = 20,
                 seed = None,
                 theta_0 = 1e-10, rho_0 = 1e-10,
                 skip_zero_columns = False):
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
            The default is True.
        flag_check_convergence: bool, optional
            Whether or not to track check convergence.
            The default is True.
        convergence_limit_iter: int, optional
            Number of iterations to check history.
            Does nothing when flag_check_convergence is False.
            Must be at maximum 1 lower than (iter_count - warmup).
            The default is 20.
        theta_0 : double, optional
            A priori value for c (used for omega).
            The default is 1e-10.
        rho_0 : double, optional
            A priori value for d (used for omega).
            The default is 1e-10.
        seed : int, optional.
            Seed to use inside samplers.
            The default is None (automatic seed).
        skip_zero_columns : bool, optional
            Whether or not to skip zero columns of M before fitting.
            Recommended if estimation collapses.
            The default is False.
        """
        
        # Init the basic structure of a model
        super().__init__(iter_count=iter_count,
                     positivity=positivity, correct_positivity_sigma=False,
                     generate_history = generate_history, 
                     flag_check_convergence = flag_check_convergence,
                     convergence_limit_iter = convergence_limit_iter,
                     theta_0 = theta_0, rho_0 = rho_0)
        
        # Save warmup
        self.warmup = warmup
        self.seed = seed
        self.skip_zero_columns = skip_zero_columns

        if self._flag_check_convergence:
            if self._iter_check_history > self._iter_count - self.warmup:
                raise ValueError("convergence_limit_iter must be smaller than (iter_count - warmup)")


    def fit(self, y, M, MTM = None, omega_hat = None, skip_standard_init = False):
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
            # Standard init

            self.init_update(y.reshape(-1,1),M)

            # Reset aggregates of samples
            self.x_samples = []
            self.omega_samples = []
            
            # Set random seed if not None
            if self.seed is not None:
                np.random.seed(self.seed)
        else:
            # Init inside bilinear model
            
            # Use old estimates as new parameters
            self.x_hat, _, self.omega_hat = self._fittedValues()
            self.x_hat = self.x_hat.reshape(-1,1)
            
            # Reset aggregates of samples
            self.x_samples = []
            self.omega_samples = []
        self.init_bilinear_prep(M, MTM=MTM, omega_hat = omega_hat)
        self._V_est_online = np.zeros((self.m,))
        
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
                effective_iter = iter_i - self.warmup
                self.save_values()
                
                if self._flag_check_convergence:
                    # Moving average for V (no need to save entire V)
                    self._V_est_online = (effective_iter * self._V_est_online + np.diag(self.V_hat))/(effective_iter+1)
                    
                    # Check only near end (no need to waste space)
                    if iter_i >= self._iter_count - self._iter_check_history:
                        self.convergence_hist()
            
            # Update history if history is set
            if self._generate_history:
                self.update_history()
        
        # For bilinear model, estimate second model
        mu_x, sigma_x, _ = self._fittedValues()
        self.xxT_hat = np.outer(mu_x, mu_x) + sigma_x
        
        # Set model as fitted
        if self._generate_history:
            self._history = self.history
        self._fitted = True
        
        if self._flag_check_convergence:
            self.convergence_check()
        
        return self


    def init_update(self, y, M):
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
        if self.skip_zero_columns:
            self._cols_keep = []
            self.M_orig = M.copy()
            for col in range(M.shape[1]):
                dotProduct = np.dot(M[:,col],M[:,col])
                if dotProduct > 0:
                    self._cols_keep.append(col)
            self.M = self.M[:,self._cols_keep]
        self.MTM = self.M.T @ self.M
        
        self.p = self.M.shape[0]
        self.m = self.M.shape[1]
        
        self.omega_hat = 1/np.ndarray.max(self.MTM)
        
        # set inital solution numerically
        if self._positivity:
            # non-negative LSQ
            scale = self.M.max() # hotfix of bug of newer versions of scipy
            self.x_hat = nnls(self.M / scale, y.reshape(-1)/scale)[0].reshape(-1,1)
        else:
            # LSQ
            self.x_hat = lsq_linear(self.M,y.reshape(-1)).x.reshape(-1,1)

    
    def init_bilinear_prep(self, M, MTM = None, omega_hat = None):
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
        
        self.M = M.copy()
        if self.skip_zero_columns:
            self.M_orig = M.copy()
            self.M = self.M[:,self._cols_keep]
        
        self.MTM = MTM
        if self.MTM is None:
            self.MTM = self.M.T @ self.M
        
        self.omega_hat = omega_hat
        if self.omega_hat is None:
            self.omega_hat = 1/np.ndarray.max(self.MTM)


    def save_values(self):
        """
        Save resulting samples of current iteration of fit.
        As model returns x and omega, these values are saved.
        """
        
        self.omega_samples.append(self.omega_hat)
        self.x_samples.append(np.copy(self.x_hat.reshape(-1)))


    def _fittedValues(self):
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
        
        # Re-add 0s to zero-columns inside mu_x -> fill 0
        if self.skip_zero_columns:
            mu_x_full = np.zeros(self.M_orig.shape[1])
            mu_x_full[self._cols_keep] = mu_x
            mu_x = mu_x_full

        # Re-add 0s to zero-columns inside sigma_x (constants have no variance -> fill 0)
        if self.skip_zero_columns:
            sigma_x_full = np.zeros((self.M_orig.shape[1], self.M_orig.shape[1]))
            sigma_x_full[np.ix_(self._cols_keep, self._cols_keep)] = sigma_x
            sigma_x = sigma_x_full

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


    def convergence_hist(self):
        """
        Historization for convergence
        """
        
        self._iter_convergence = (self._iter_convergence + 1) % self._iter_check_history

        x_hat_est = np.mean(np.array(self.x_samples), axis=0)
        omega_hat_est = np.mean(self.omega_samples)
        
        self._convergence_x[self._iter_convergence] = np.linalg.norm(x_hat_est, 1)
        self._convergence_omega[self._iter_convergence] = omega_hat_est
        self._convergence_V[self._iter_convergence] = self._V_est_online        

