import numpy as np
from models.gibbs_lin.GibbsLinearBayesian import GibbsLinearBayesian
from models.modelUtils import truncnormSampling


class GibbsRidge(GibbsLinearBayesian):
    """
    Bayesian Ridge Regression Model - Gibbs sampling
    Presented in (DOI): https://doi.org/10.48550/arXiv.1706.06908
    
    Uses scalar v to create v*I matrix.
    This is corresponds to the ARD prior, creating ridge regression.
    """
    
    def __init__(self, iter_count: int = 1100, warmup: int = 100,
                 positivity: bool = False,
                 x_0: np.ndarray | None = None,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 seed: int | None = None,
                 theta_0: float = 1e-10, rho_0: float = 1e-10,
                 alpha_0: float = 1e-10, beta_0: float = 1e-10, v_0: float = 1.0,
                 skip_zero_columns: bool = False,
                 show_progress: bool = False) -> None:
        """
        Initialization of the model.
        Mainly prior params are saved and modifications to fit.

        Parameters
        ----------
        iter_count : int, optional
            Number of iterations of fit-loop. Must be strictly larger than warmup.
            The default is 1100.
        warmup : int, optional
            Length of warmup period (measurements taken during this period will not be used to estimate parameters).
            The default is 100.
        positivity : bool, optional
            Whether or not to enforce positivity.
            The default is False.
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
            Must be at maximum 1 lower than (iter_count - warmup).
            The default is 20.
        seed : None/int, optional
            Seed of RNG, or None for random initial seed.
            The default is None.
        theta_0 : double, optional
            Prior value for theta (used for omega).
            The default is 1e-10.
        rho_0 : double, optional
            Prior value for rho (used for omega).
            The default is 1e-10.
        alpha_0 : double, optional
            Prior value for alpha (used for V).
            The default is 1e-10.
        beta_0 : double, optional
            Prior value for beta (used for V).
            The default is 1e-10.
        v_0 : double, optional
            Prior value for elements of V (used for V).
            The default is 1.0.
        skip_zero_columns : bool, optional
            Whether or not to skip zero columns of M before fitting.
            Recommended if estimation collapses.
            The default is False.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is False.
        """

        # Init the basic structure of a model
        super().__init__(iter_count=iter_count, warmup = warmup,
                     positivity=positivity,
                     x_0=x_0,
                     generate_history = generate_history,
                     flag_check_convergence = flag_check_convergence,
                     convergence_limit_iter = convergence_limit_iter,
                     seed=seed,
                     theta_0 = theta_0, rho_0 = rho_0,
                     skip_zero_columns = skip_zero_columns,
                     show_progress = show_progress)
        
        # Prior values
        self.alpha_0 = alpha_0
        self.beta_0 = beta_0
        self.v_0 = v_0


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Init before update. Sets up variables before optimization starts.
        Split from init as this requires y and M.

        For ridge: sets V_hat to corresponding v_0

        Parameters
        ----------
        y : np.array, (p,1)
            vector of measurements.
        M : np.array, (p,m)
            SRS matrix of system.
        """
        super()._init_update(y,M)
        self.V_hat = self.v_0 * np.eye(self.m)


    def _update_omega(self) -> None:
        """
        Method that updates omega
        """

        theta = self.theta_0 + self.p/2
        rho = self.rho_0\
            + (1/2) * np.sum(np.power((self.M @ self.x_hat)-self.y,2))

        # 1/rho = rate into shape
        self.omega_hat = np.random.gamma(theta, 1/rho)


    def _update_V(self) -> None:
        """
        Method that updates V
        """
        
        # update V
        alpha = self.alpha_0 + self.m/2
        beta = self.beta_0 + 1/2 * np.dot(self.x_hat.reshape(-1), self.x_hat.reshape(-1))

        # 1/beta = rate into shape
        self.V_hat = np.random.gamma(alpha,1/beta) * np.eye(self.m)


    def _update_x(self) -> None:
        """
        Method that updates x
        
        As a result, updates x_hat, xxT_hat, sigma_x_hat
        """
        
        # Prep vector to save results to
        mu_x = np.zeros((self.m, 1))
        
        # Update each element of x
        for j in range(self.m):
            if j == 0:
                # First iter set remainder (needed for update)
                yRemainder = np.copy(self.y)
                yRemainder = yRemainder - (self.M[:,1:] @ (self.x_hat[1:,:]))
            else:
                # Update remainder to always subtract calculated x
                yRemainder = yRemainder\
                    + (self.M[:,j] * (self.x_hat[j,0])).reshape(-1,1)\
                    - (self.M[:,j-1] * (mu_x[j-1,0])).reshape(-1,1)
            
            # For numerical stability
            if np.dot(self.M[:,j],self.M[:,j]) <= 1e-20:
                mu_x[j,0] = self.x_hat[j,0]
                continue
            
            # Calculate sigma for given x
            sigma_x_j = 1/(self.omega_hat * np.dot(self.M[:,j],self.M[:,j]) + self.V_hat[j,j])
            if self.omega_hat == 0:
                sigma_x_j = 0
            
            # In case sigma is 0, just return
            if sigma_x_j == 0:
                mu_x[j,0] = self.x_hat[j,0]
                continue
            
            # Calculate mu x
            mu_x_j = sigma_x_j * self.omega_hat * np.dot(yRemainder[:,0], self.M[:,j])
                
            # Sample either from tN or N
            if self._positivity:
                sampled_x = truncnormSampling(mu_x_j, np.sqrt(sigma_x_j))
            else:
                sampled_x = np.random.normal(mu_x_j, np.sqrt(sigma_x_j))
            mu_x[j,0] = sampled_x
        self.x_hat = mu_x


    def _update_V_x0(self) -> None:
        """
        Method that updates V, using the passed initial guess x_0.
        """

        # update V
        alpha = self.alpha_0 + self.m/2
        beta = self.beta_0 + 1/2 * np.dot((self.x_hat - self._x_0).reshape(-1), (self.x_hat - self._x_0).reshape(-1))

        # 1/beta = rate into shape
        self.V_hat = np.random.gamma(alpha,1/beta) * np.eye(self.m)


    def _update_x_x0(self) -> None:
        """
        Method that updates x, using the passed initial guess x_0.

        As a result, updates x_hat, xxT_hat, sigma_x_hat
        """

        # Prep vector to save results to
        mu_x = np.zeros((self.m, 1))

        # Update each element of x
        for j in range(self.m):
            if j == 0:
                # First iter set remainder (needed for update)
                yRemainder = np.copy(self.y)
                yRemainder = yRemainder - (self.M[:,1:] @ (self.x_hat[1:,:]))
            else:
                # Update remainder to always subtract calculated x
                yRemainder = yRemainder\
                    + (self.M[:,j] * (self.x_hat[j,0])).reshape(-1,1)\
                    - (self.M[:,j-1] * (mu_x[j-1,0])).reshape(-1,1)

            # For numerical stability
            if np.dot(self.M[:,j],self.M[:,j]) <= 1e-20:
                mu_x[j,0] = self.x_hat[j,0]
                continue

            # Calculate sigma for given x
            sigma_x_j = 1/(self.omega_hat * np.dot(self.M[:,j],self.M[:,j]) + self.V_hat[j,j])
            if self.omega_hat == 0:
                sigma_x_j = 0

            # In case sigma is 0, just return
            if sigma_x_j == 0:
                mu_x[j,0] = self.x_hat[j,0]
                continue

            # Calculate mu x, shifted by prior mean x_0 (weighted by V_hat's precision)
            mu_x_j = sigma_x_j * (self.omega_hat * np.dot(yRemainder[:,0], self.M[:,j]) + self.V_hat[j,j] * self._x_0[j,0])

            # Sample either from tN or N
            if self._positivity:
                sampled_x = truncnormSampling(mu_x_j, np.sqrt(sigma_x_j))
            else:
                sampled_x = np.random.normal(mu_x_j, np.sqrt(sigma_x_j))
            mu_x[j,0] = sampled_x
        self.x_hat = mu_x
