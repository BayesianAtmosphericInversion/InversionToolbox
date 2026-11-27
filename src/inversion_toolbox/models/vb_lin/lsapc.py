"""
LS-APC regression model with Variational Bayes (LSAPC).
Check the class description for more details.
"""

from typing import Literal

import numpy as np

from inversion_toolbox.models import model_utils
from inversion_toolbox.models.vb_lin.vb_linear_bayesian import VBLinearBayesian


class LSAPC(VBLinearBayesian):
    """
    LS-APC Regression Model
    Presented at (DOI): https://doi.org/10.5194/gmd-9-4297-2016

    Uses LVLT decomposition to enforce sparsity and smoothness.

    Attributes
    ----------
    x_hat : np.ndarray, (n, 1)
        Posterior mean of x.
    sigma_x_hat : np.ndarray, (n, n)
        Posterior covariance of x.
    xxT_hat : np.ndarray, (n, n)
        Posterior second moment of x, E[x x^T].
    omega_hat : float
        Posterior mean of omega, the precision (inverse variance) of the measurement noise.
    V_hat : np.ndarray, (n, n)
        Posterior mean of the diagonal matrix V (Upsilon in the article).
    L_hat : np.ndarray, (n, n)
        Posterior mean of the lower bidiagonal matrix L: ones on the diagonal and
        l_j on the first subdiagonal.
    sigma_lj_hat : np.ndarray, (n-1,)
        Posterior variance of each l_j.
    psi_hat : np.ndarray, (n-1,)
        Posterior mean of psi_j, the precision of l_j.
    LVLT_hat : np.ndarray, (n, n)
        Posterior mean of L V L^T, the prior precision of x.
    history : dict or None
        Per-iteration x_hat and omega_hat, filled by fit() when generate_history=True.
        Read it with getHistory().
    """

    def __init__(self, iter_count: int = 100,
                 positivity: bool = False, correct_positivity_sigma: bool = True,
                 x_0: np.ndarray | None = None,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 theta_0: float = 1e-10, rho_0: float = 1e-10,
                 alpha_0: float = 1e-10, beta_0: float = 1e-10, v_0: float = 1.0,
                 l_0: float = -1.0, zeta_0: float = 1e-2, nu_0: float = 1e-2,
                 covariance_clip_mode: Literal["warn", "silent", "off"] = "warn",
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
            Note: sigma_x_hat returned by self.getFittedValues() with positivity=True has off-diagonals always equal to 0 due to approximation of truncated normal. If you want meaningful estimates of off-diagonal values, please use with correct_positivity_sigma=True
            The default is False.
        correct_positivity_sigma : bool, optional
            Whether or not to correct positivity. The default is True.
            Note: this utilizes a heuristic that estimates even off-diagonal terms of sigma_x_hat.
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
        alpha_0 : float, optional
            Prior value for alpha_j (used for V).
            The default is 1e-10.
        beta_0 : float, optional
            Prior value for beta_j (used for V).
            The default is 1e-10.
        v_0 : float, optional
            Prior value for elements of V (used for V).
            The default is 1.0.
        l_0 : float, optional
            Prior value for elements of L (used for L).
            The default is -1.0.
        zeta_0 : float, optional
            Prior value for zeta_j (used for L).
            The default is 1e-2.
        nu_0 : float, optional
            Prior value for nu_j (used for L).
            The default is 1e-2.
        covariance_clip_mode : {"warn", "silent", "off"}, optional
            How to handle sigma_x_hat's diagonal coming back negative from an
            ill-conditioned _update_x inversion. See VBLinearBayesian.
            The default is "warn".
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is True.
        """

        # Init the basic structure of a model
        super().__init__(iter_count=iter_count,
                     positivity=positivity, correct_positivity_sigma=correct_positivity_sigma,
                     x_0=x_0,
                     generate_history = generate_history,
                     flag_check_convergence = flag_check_convergence,
                     convergence_limit_iter = convergence_limit_iter,
                     theta_0 = theta_0, rho_0 = rho_0,
                     covariance_clip_mode = covariance_clip_mode,
                     show_progress = show_progress)

        # Prior values
        self.alpha_0,self.beta_0 = alpha_0, beta_0
        self.v_0 = v_0
        self.l_0 = l_0
        self.zeta_0, self.nu_0 = zeta_0, nu_0

        # Estimates (set in _init_update, which requires M, and updated during fit)
        self.V_hat = None
        self.L_hat = None
        self.sigma_lj_hat = None
        self.psi_hat = None
        self.LVLT_hat = None
        # E[(x - x_0)(x - x_0)^T], only used with a prior guess x_0 (set in _update_V_x0)
        self._delta_xxT_hat = None


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Init before update. Sets up variables before optimisation starts.
        Split from init as this requires y and M.

        For LSAPC:
            sets V_hat to corresponding v_0,
            sets structure of L_hat to be lower triangular,
            prepares array for calculation of second moments of L_hat.

        Parameters
        ----------
        y : np.ndarray, (p,1)
            vector of measurements.
        M : np.ndarray, (p,n)
            SRS matrix of system.
        """

        super()._init_update(y,M)
        self.V_hat = self.v_0 * np.eye(self.n)

        # Create L matrix corresponding as describe in LS-APC
        self.L_hat = np.eye(self.n)
        self.L_hat[1:,:self.n-1] += self.l_0 * np.diag(np.ones(self.n-1))

        # -1 for the absence of l in the last column (slight memory saving)
        self.sigma_lj_hat = np.zeros(self.n-1)
        self.psi_hat = np.ones(self.n-1)

        self.LVLT_hat = self.L_hat @ self.V_hat @ self.L_hat.T  # + 0 (in general +2nd moment)
        # +0 as tmpLVLT is assumed 0 a priori


    def _calculate_LVLT_hat(self) -> None:
        """
        Method that updates LVLT
        """

        tmpLVLT = np.zeros((self.n, self.n))
        tmpLVLT[1:,1:] = np.multiply(np.diag(self.sigma_lj_hat), self.V_hat[:self.n-1,:self.n-1])
        self.LVLT_hat = self.L_hat @ self.V_hat @ self.L_hat.T + tmpLVLT


    def _update_x(self) -> None:
        """
        Method that updates x

        As a result, updates x_hat, xxT_hat, sigma_x_hat
        """

        self.sigma_x_hat = np.linalg.inv(self.omega_hat * self.MTM + self.LVLT_hat)
        self.sigma_x_hat = model_utils.clipCovarianceDiag(self.sigma_x_hat, self._covariance_clip_mode)
        mu_x = self.sigma_x_hat @ (self.omega_hat * self.M.T @ self.y)

        # save results
        self.x_hat = mu_x
        self.xxT_hat = self.sigma_x_hat + mu_x @ mu_x.T


    def _update_V(self) -> None:
        """
        Method that updates V
        """

        # Calculates LTxxTL needed for update of V
        tmpPrep = np.zeros((self.n, self.n))
        tmpPrep[:self.n-1,:self.n-1] = np.multiply(np.diag(self.sigma_lj_hat), np.diag(self.xxT_hat[1:,1:]))
        bPrep = self.L_hat.T @ self.xxT_hat @ self.L_hat + tmpPrep

        # update V_hat itself
        for j in range(self.V_hat.shape[1]):
            alpha_j = self.alpha_0 + 1/2
            beta_j = self.beta_0 + 1/2 * bPrep[j, j]
            self.V_hat[j,j] = alpha_j / beta_j


    def _update_L_psi(self) -> None:
        """
        Method that updates L and psi (parameter of variance)
        """

        for j in range(0,self.n-1):
            # update l_j
            self.sigma_lj_hat[j] = 1/(self.V_hat[j,j] * self.xxT_hat[j+1,j+1] + self.psi_hat[j])
            self.L_hat[j+1,j] = self.sigma_lj_hat[j] * (-self.V_hat[j,j] * self.xxT_hat[j,j+1] + self.l_0 * self.psi_hat[j])

            # update psi_j
            zeta_j = self.zeta_0 + 1/2
            posPart_h = self.L_hat[j+1,j] * self.L_hat[j+1,j]\
                + self.sigma_lj_hat[j] + self.l_0**2

            negPart_h = -2*self.l_0 * self.L_hat[j+1,j]

            nu_j = self.nu_0 + 1/2 * (posPart_h + negPart_h)
            self.psi_hat[j] = zeta_j/nu_j
        self._calculate_LVLT_hat()


    def _update_omega(self) -> None:
        """
        Method that updates omega
        """

        theta = self.theta_0 + self.p/2
        rho = self.rho_0 + (1/2) * ((self.y.T @ self.y)[0,0]
                                - 2 * (self.y.T @ self.M @ self.x_hat)[0,0]
                                + (np.trace(self.xxT_hat @ self.MTM)))
        self.omega_hat = theta/rho


    def _update_x_x0(self) -> None:
        """
        Method that updates x, using the passed prior guess x_0.

        As a result, updates x_hat, xxT_hat, sigma_x_hat
        """


        self.sigma_x_hat = np.linalg.inv(self.omega_hat * self.MTM + self.LVLT_hat)
        self.sigma_x_hat = model_utils.clipCovarianceDiag(self.sigma_x_hat, self._covariance_clip_mode)
        mu_x = self.sigma_x_hat @ (self.omega_hat * self.M.T @ self.y + self.LVLT_hat @ self._x_0)

        # save results
        self.x_hat = mu_x
        self.xxT_hat = self.sigma_x_hat + mu_x @ mu_x.T


    def _update_V_x0(self) -> None:
        """
        Method that updates V, using the passed prior guess x_0.
        """

        # E[(x - x_0)(x - x_0)^T] -- computed here (not in _update_x_x0) so that it uses
        # the moments of x after the positivity truncation; also used by _update_L_psi_x0
        self._delta_xxT_hat = (self.xxT_hat - self._x_0 @ self.x_hat.T
                        - self.x_hat @ self._x_0.T + self._x_0 @ self._x_0.T)

        tmpPrep = np.zeros((self.n, self.n))
        tmpPrep[:self.n-1,:self.n-1] = np.multiply(np.diag(self.sigma_lj_hat), np.diag(self._delta_xxT_hat[1:,1:]))
        bPrep = self.L_hat.T @ self._delta_xxT_hat @ self.L_hat + tmpPrep

        for j in range(self.V_hat.shape[1]):
            alpha_j = self.alpha_0 + 1/2
            beta_j = self.beta_0 + 1/2 * bPrep[j, j]
            self.V_hat[j,j] = alpha_j / beta_j


    def _update_L_psi_x0(self) -> None:
        """
        Method that updates L and psi (parameter of variance), using the
        passed prior guess x_0.
        """

        for j in range(0, self.n-1):
            # update l_j
            self.sigma_lj_hat[j] = 1/(self.V_hat[j,j] * self._delta_xxT_hat[j+1,j+1] + self.psi_hat[j])
            self.L_hat[j+1,j] = self.sigma_lj_hat[j] * (-self.V_hat[j,j] * self._delta_xxT_hat[j,j+1] + self.l_0 * self.psi_hat[j])

            # update psi_j — unchanged, depends only on L_hat/sigma_lj_hat/l_0
            zeta_j = self.zeta_0 + 1/2
            posPart_h = self.L_hat[j+1,j] * self.L_hat[j+1,j]\
                + self.sigma_lj_hat[j] + self.l_0**2
            negPart_h = -2*self.l_0 * self.L_hat[j+1,j]

            nu_j = self.nu_0 + 1/2 * (posPart_h + negPart_h)
            self.psi_hat[j] = zeta_j/nu_j
        self._calculate_LVLT_hat()
