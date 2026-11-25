"""
Base Gibbs sampling linear Bayesian model (GibbsLinearBayesian): burn-in and sampling loop.
Check the class description for more details.
"""

import warnings
from typing import Self

import numpy as np
from scipy.optimize import lsq_linear, nnls
from tqdm import tqdm

from inversion_toolbox.models.general_model import LinearBayesianModel, ConvergenceWarning


class GibbsLinearBayesian(LinearBayesianModel):
    """
    Class that implements basic Gibbs model.
    Main changes:
        - order of updates inside fit(),
        - prep for online mean for omega,
        - _update_x is responsible for positivity enforcement unlike VB.

    Serves as a guide for use in custom models and provides basic updates.
    Also provides functions for calculating moments of truncated normal for x.

    Note within Gibbs family: compared to publications cited within models,
    we are sampling x_i and not entire vector x. This allows us to not use
    approximative method for utilzing truncated Normal distribution.
    """

    def __init__(self, iter_count: int = 1100, warmup: int = 100,
                 positivity: bool = False,
                 x_0: np.ndarray | None = None,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 seed: int | None = None,
                 theta_0: float = 1e-10, rho_0: float = 1e-10,
                 show_progress: bool = True) -> None:
        """
        Initialization of the model.
        Mainly a priori params are saved and modifications to fit.

        Parameters
        ----------
        iter_count : int, optional
            Number of iterations of fit-loop. Must be strictly larger than warmup.
            The default is 1100.
        warmup: int, optional
            Number of iterations of fit-loop which will discard sample.
            The default is 100.
        positivity : bool, optional
            Whether or not to enforce positivity.
            The default is False.
        x_0 : np.array, (n,) or None, optional
            Prior guess for x. If passed, _update_x_x0 is called instead of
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
            Must be at lower or equal than (iter_count - warmup).
            The default is 20.
        seed : int, optional.
            Seed to use inside samplers.
            The default is None (automatic seed).
        theta_0 : double, optional
            A priori value for theta (used for omega).
            The default is 1e-10.
        rho_0 : double, optional
            A priori value for rho (used for omega).
            The default is 1e-10.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is True.
        """

        # Init the basic structure of a model
        super().__init__(iter_count=iter_count,
                     positivity=positivity,
                     x_0=x_0,
                     generate_history = generate_history,
                     flag_check_convergence = flag_check_convergence,
                     convergence_limit_iter = convergence_limit_iter,
                     theta_0 = theta_0, rho_0 = rho_0,
                     show_progress = show_progress)

        # Save warmup
        self.warmup = warmup
        self.seed = seed
        # Model's own random generator (created from seed in fit), keeps numpy's global RNG untouched
        self._rng = None

        # Samples kept after warmup (reset at the start of every fit)
        self.x_samples = None
        self.omega_samples = None
        # Running mean of diag(V_hat) over the kept samples, used by the convergence check (set in fit)
        self._V_est_online = None

        if iter_count <= warmup:
            raise ValueError("iter_count must be strictly larger than warmup")

        if self._flag_check_convergence:
            if self._iter_check_history > self._iter_count - self.warmup:
                raise ValueError("convergence_limit_iter must be lower or equal than (iter_count - warmup)")


    def fit(self, y: np.ndarray, M: np.ndarray, MTM: np.ndarray | None = None,
            omega_hat: float | None = None, skip_standard_init: bool = False) -> Self:
        """
        Main loop of the algorithm. Calls updates implemented in child classes.

        Parameters
        ----------
        y : np.array, (p,)
            measurements, assumed: y = Mx + epsilon.
        M : np.array, (p,n)
            SRS matrix (matrix of linear system).
        MTM : np.array, (n,n), optional
            Second moment of M. If None, calculated by M.T @ M.
            The default is None.
        omega_hat : double, optional
            Input omega_hat. If None, calculated as inverse of max of second moment of M.
            The default is None.
        skip_standard_init : bool, optional
            Whether or not to skip standard init. Used for bilinear model.
            The default is False.

        Raises
        ------
        ValueError
            If skip_standard_init is True but the model has not been fitted yet.
        """

        # Warm start needs the samples of a previous, completed fit
        if skip_standard_init and not self._fitted:
            raise ValueError("skip_standard_init=True requires a previously fitted model; "
                             "call fit() with skip_standard_init=False first.")
        self._fitted = False

        # Initialize model with data
        if not skip_standard_init:
            # Standard init

            self._init_update(y.reshape(-1,1),M)

            # Reset aggregates of samples
            self.x_samples = []
            self.omega_samples = []

            # New generator from seed (seed=None -> fresh, unpredictable state)
            # A warm start (skip_standard_init=True) keeps the generator and continues its stream
            self._rng = np.random.default_rng(self.seed)
        else:
            # Init inside bilinear model

            # Use old estimates as new parameters
            self.x_hat, _, self.omega_hat = self._fitted_values()
            self.x_hat = self.x_hat.reshape(-1,1)

            # Reset aggregates of samples
            self.x_samples = []
            self.omega_samples = []
        self._init_bilinear_prep(M, MTM=MTM, omega_hat = omega_hat)
        self._V_est_online = np.zeros((self.n,))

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

            # update omega
            self._update_omega()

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

            # update x (y = Mx), responsible for positivity enforcement. If an
            # prior guess x_0 was passed, defer to the x_0-aware update instead
            # (see _update_x_x0 in child classes).
            if self._x_0 is not None:
                self._update_x_x0()
            else:
                self._update_x()

            # Save samples for needed distributions, but skip warmup samples
            if iter_i >= self.warmup:
                effective_iter = iter_i - self.warmup
                self._save_values()

                if self._flag_check_convergence:
                    # Moving average for V (no need to save entire V)
                    self._V_est_online = (effective_iter * self._V_est_online + np.diag(self.V_hat))/(effective_iter+1)

                    # Check only near end (no need to waste space)
                    if iter_i >= self._iter_count - self._iter_check_history:
                        self._convergence_hist()

            # Update history if history is set
            if self._generate_history:
                self._update_history()

        # For bilinear model, estimate second model
        mu_x, sigma_x, _ = self._fitted_values()
        self.xxT_hat = np.outer(mu_x, mu_x) + sigma_x

        # Set model as fitted
        if self._generate_history:
            self._history = self.history
        self._fitted = True

        if self._flag_check_convergence:
            if self._iter_count - self.warmup >= self._iter_check_history:
                self._convergence_check()
            else:
                # Not enough post-warmup iterations this call to fill the convergence-check
                # window: skip rather than compare against unset (None) history slots or
                # silently report convergence with no evidence for it.
                warnings.warn(
                    f"Skipping convergence check: iter_count - warmup ({self._iter_count - self.warmup}) "
                    f"is smaller than convergence_limit_iter ({self._iter_check_history}), so the "
                    "check window could not be filled this fit() call.",
                    ConvergenceWarning, stacklevel=2,
                )

        return self


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Init before update. Sets up variables before optimisation starts.
        Split from init as this requires y and M.

        Parameters
        ----------
        y : np.array, (p,1)
            vector of measurements.
        M : np.array, (p,n)
            SRS matrix of system.
        """

        self.y = y.copy()

        self.M = M.copy()
        self.MTM = self.M.T @ self.M

        self.p = self.M.shape[0]
        self.n = self.M.shape[1]

        self.omega_hat = 1/np.ndarray.max(self.MTM)

        # set inital solution numerically
        if self._positivity:
            # non-negative LSQ
            scale = self.M.max() # hotfix of bug of newer versions of scipy
            self.x_hat = nnls(self.M / scale, y.reshape(-1)/scale)[0].reshape(-1,1)
        else:
            # LSQ
            self.x_hat = lsq_linear(self.M,y.reshape(-1)).x.reshape(-1,1)

        # -1 so the loop's pre-increment (self._fit_iter += 1, see fit()) lands on 0
        self._fit_iter = -1


    def _init_bilinear_prep(self, M: np.ndarray, MTM: np.ndarray | None = None,
                            omega_hat: float | None = None) -> None:
        """
        Additional init part for bilinear model.
        To be fully compatible, model needs to take in matrix M, MTM and omega_hat.

        Parameters
        ----------
        M : np.array, (p,n)
            SRS matrix (matrix of linear system).
        MTM : np.array, (n,n), optional
            Second moment of M. If None, calculated by M.T @ M.
            The default is None.
        omega_hat : double, optional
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


    def _save_values(self) -> None:
        """
        Save resulting samples of current iteration of fit.
        As model returns x and omega, these values are saved.
        """

        self.omega_samples.append(self.omega_hat)
        self.x_samples.append(np.copy(self.x_hat.reshape(-1)))


    def _fitted_values(self) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Getter for fitted values: x_hat, sigma_x_hat, omega_hat.
        Values are estimated unbiased (sample mean and sample cov with 1 ddof).

        Returns
        -------
        mu_x : np.array, (n,)
            expected value of vector x.
        sigma_x : np.array, (n,n)
            expected value of sigma_x.
        omega_hat : double
            scalar representing accuracy of model (Inverse variance of noise).
        """

        mu_x = np.mean(np.array(self.x_samples), axis=0)
        # atleast_2d: np.cov returns a 0-d array for n=1, keep (n,n) shape
        sigma_x = np.atleast_2d(np.cov(np.array(self.x_samples), ddof=1, rowvar=False))
        omega = np.mean(self.omega_samples)

        return mu_x, sigma_x, omega


    def getFittedSamples(self) -> tuple[list[np.ndarray], list[float]]:
        """
        Getter for fitted values: x_samples, omega_samples

        Returns
        -------
        x_samples : list(np.array, (n,))
            estimated samples of vector x.
        omega_samples : list(double)
            estimated samples of omega.
        """

        return self.x_samples, self.omega_samples


    def _convergence_hist(self) -> None:
        """
        Historization for convergence.

        Accumulates the L1 movement of x_hat, omega_hat and the online V_hat estimate
        between consecutive iterations of the check window, rather than storing every
        snapshot -- see VBLinearBayesian._convergence_hist for why.
        """

        self._iter_convergence = (self._iter_convergence + 1) % self._iter_check_history

        x_hat_est = np.mean(np.array(self.x_samples), axis=0)
        omega_hat_est = np.mean(self.omega_samples)

        if self._convergence_x_prev is not None:
            self._convergence_x_movement += np.linalg.norm(x_hat_est - self._convergence_x_prev, 1)
        self._convergence_x_prev = x_hat_est.copy()

        if self._convergence_omega_prev is not None:
            self._convergence_omega_movement += abs(omega_hat_est - self._convergence_omega_prev)
        self._convergence_omega_prev = omega_hat_est

        # Judged on the average per-component change, not the sum -- see
        # VBLinearBayesian._convergence_hist for why (individual V components can stay
        # volatile without indicating real non-convergence).
        if self._convergence_V_prev is not None:
            self._convergence_V_movement += np.mean(np.abs(self._V_est_online - self._convergence_V_prev))
        self._convergence_V_prev = self._V_est_online.copy()


    def _update_x(self) -> None:
        """
        Method that updates x. Responsible for positivity enforcement.
        """

        # Default unimplemented - implemented in child classes


    def _update_V(self) -> None:
        """
        Method that updates V

        Note: in articles marked as Upsilon.
        """

        # Does nothing - keeps V as initialised
        return


    def _update_L_psi(self) -> None:
        """
        Method that updates L and psi
        """

        # Does nothing - keeps L as initialised
        return


    def _update_omega(self) -> None:
        """
        Method that updates omega
        """

        # Default unimplemented - implemented in child classes


    def _update_x_x0(self) -> None:
        """
        Method that updates x, using the passed prior guess x_0.
        Responsible for positivity enforcement.
        """

        # Default unimplemented - implemented in child classes


    def _update_V_x0(self) -> None:
        """
        Method that updates V, using the passed prior guess x_0.
        """

        # Default unimplemented - implemented in child classes


    def _update_L_psi_x0(self) -> None:
        """
        Method that updates L and psi, using the passed prior guess x_0.
        """

        # Default unimplemented - implemented in child classes
