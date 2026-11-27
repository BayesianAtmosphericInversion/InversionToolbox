"""
True release model (TrueReleaseModel): x fixed to the ground truth, only omega is updated.
Check the class description for more details.
"""

from typing import Self

import numpy as np
from inversion_toolbox.models.general_model import LinearBayesianModel


class TrueReleaseModel(LinearBayesianModel):
    """
    True release model - a wrapper class around true release for BilinearModel.

    Attributes
    ----------
    x_hat : np.ndarray, (n, 1)
        The true release x_true, fixed at construction and never updated by fit().
    sigma_x_hat : np.ndarray, (n, n)
        Zero matrix, as the true release has no uncertainty.
    xxT_hat : np.ndarray, (n, n)
        Second moment of x, x_true x_true^T.
    omega_hat : float
        Posterior mean of omega, the precision (inverse variance) of the measurement
        noise, given x_true. None until fit() is called.
    """

    def __init__(self, x_true: np.ndarray, theta_0: float = 1e-10, rho_0: float = 1e-10) -> None:
        """
        Initialization of the model.
        Mainly prior params are saved and modifications to fit.

        Parameters
        ----------
        x_true : np.ndarray, (n,)
            True release (x_true).
        theta_0 : float, optional
            Prior value for theta (used for omega).
            The default is 1e-10.
        rho_0 : float, optional
            Prior value for rho (used for omega).
            The default is 1e-10.
        """

        # Init the basic structure of a model
        # iter_count is set to 1 as x is known (passed via x_true)
        super().__init__(iter_count=1,
                     positivity=False,
                     flag_check_convergence = False,
                     generate_history = False, theta_0 = theta_0, rho_0 = rho_0)

        # Prior values
        self.x_hat = x_true.reshape(-1,1)
        self.xxT_hat = np.outer(x_true,x_true)

        # As it is ground truth, it has no variance
        self.sigma_x_hat = np.zeros_like(self.xxT_hat)


    def fit(self, y: np.ndarray, M: np.ndarray, MTM: np.ndarray | None = None,
            omega_hat: float | None = None, skip_standard_init: bool = False) -> Self:
        """
        Fit of the model. x is fixed, so a single pass updates only omega.

        Parameters
        ----------
        y : np.ndarray, (p,)
            measurements, assumed: y = Mx + epsilon.
        M : np.ndarray, (p,n)
            SRS matrix (matrix of linear system).
        MTM : np.ndarray, (n,n), optional
            Second moment of M. If None, calculated by M.T @ M.
            Used for bilinear model (second moment of M_tilde).
            The default is None.
        omega_hat : float, optional
            Input omega_hat. If None, calculated as 1/max(MTM).
            The default is None.
        skip_standard_init : bool, optional
            Whether or not to skip standard init. Used for bilinear model.
            The default is False.

        Raises
        ------
        ValueError
            If skip_standard_init is True but the model has not been fitted yet.
        """

        # Warm start needs the state of a previous, completed fit
        if skip_standard_init and not self._fitted:
            raise ValueError("skip_standard_init=True requires a previously fitted model; "
                             "call fit() with skip_standard_init=False first.")
        self._fitted = False

        # Initialize model with data
        if not skip_standard_init:
            self._init_update(y.reshape(-1,1),M)
        self._init_bilinear_prep(M, MTM=MTM, omega_hat = omega_hat)

        # Cumulative iteration counter
        self._fit_iter += 1
        self._update_omega()

        # Set model as fitted
        self._fitted = True

        return self


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Init before update. Sets up variables before optimisation starts.
        Splitted from init as this requires y and M.

        Parameters
        ----------
        y : np.ndarray, (p,1)
            vector of measurements.
        M : np.ndarray, (p,n)
            SRS matrix of system.
        """

        super()._init_update(y,M)
        # Check validity
        if M.shape[1] != self.x_hat.shape[0]:
            raise ValueError("Shape mismatch on x_true and M")


    def _update_omega(self) -> None:
        """
        Method that updates omega
        """

        theta = self.theta_0 + self.p/2
        rho = self.rho_0 + (1/2) * ((self.y.T @ self.y)[0,0]
                                - 2 * (self.y.T @ self.M @ self.x_hat)[0,0]
                                + (np.trace(self.xxT_hat @ self.MTM)))
        self.omega_hat = theta/rho
