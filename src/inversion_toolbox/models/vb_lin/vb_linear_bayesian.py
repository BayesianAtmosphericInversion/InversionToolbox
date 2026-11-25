"""
Base Variational Bayes linear Bayesian model (VBLinearBayesian): fit loop, positivity and convergence check.
Check the class description for more details.
"""

import warnings
from typing import Literal, Self

import numpy as np
from tqdm import tqdm

from inversion_toolbox.models import model_utils
from inversion_toolbox.models.general_model import LinearBayesianModel, ConvergenceWarning


class VBLinearBayesian(LinearBayesianModel):
    """
    Class that implements the basic Variational Bayes (VB) model.

    Main features:
        - order of updates inside fit(): x, (positivity), V, L/psi, omega,
        - positivity of x enforced after _update_x by a truncated-normal moment match,
        - covariance clipping of sigma_x_hat (inversion in _update_x can be ill-conditioned).

    Serves as a guide for use in custom models and provides the update stubs.
    Also provides functions for calculating moments of truncated normal for x.
    """

    def __init__(self, iter_count: int = 100,
                 positivity: bool = False, correct_positivity_sigma: bool = True,
                 x_0: np.ndarray | None = None,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 theta_0: float = 1e-10, rho_0: float = 1e-10,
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
            The default is False.
        correct_positivity_sigma : bool, optional
            Whether or not to correct positivity. The default is True.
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
            Must be at lower or equal than iter_count.
            The default is 20.
        theta_0 : double, optional
            Prior value for theta (used for omega).
            The default is 1e-10.
        rho_0 : double, optional
            Prior value for rho (used for omega).
            The default is 1e-10.
        covariance_clip_mode : {"warn", "silent", "off"}, optional
            How to handle sigma_x_hat's diagonal coming back negative from an
            ill-conditioned _update_x inversion (mathematically impossible, but possible in
            floating point). "warn" floors it to a tiny positive value and raises a
            RuntimeWarning; "silent" floors it the same way without warning; "off" leaves
            sigma_x_hat untouched (restores the pre-clip behaviour).
            The default is "warn".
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

        self._correct_positivity_sigma = correct_positivity_sigma

        if covariance_clip_mode not in ("warn", "silent", "off"):
            raise ValueError(
                f"Unknown covariance_clip_mode '{covariance_clip_mode}'; expected one of "
                "'warn', 'silent', 'off'."
            )
        self._covariance_clip_mode = covariance_clip_mode

        # sigma_x_hat before the positivity step (set in _enforce_positivity_x,
        # used by _positivity_sigma_correction)
        self.sigma_x_hat_prep = None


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
            Used for bilinear model (second moment of M_tilde).
            The default is None.
        omega_hat : double, optional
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

            # update x (y = Mx). If an prior guess x_0 was passed, defer to the
            # x_0-aware update instead (see _update_x_x0 in child classes).
            if self._x_0 is not None:
                self._update_x_x0()
            else:
                self._update_x()

            # enforce positivity of x
            if self._positivity:
                self._enforce_positivity_x()
                if self._correct_positivity_sigma:
                    self._positivity_sigma_correction()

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

            # update omega
            self._update_omega()

            # update history for convergence only
            if self._flag_check_convergence:
                # Check only near end (no need to waste space)
                if iter_i >= self._iter_count - self._iter_check_history:
                    self._convergence_hist()

            # Update history if history is set
            if self._generate_history:
                self._update_history()

        # Set model as fitted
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
                warnings.warn(
                    f"Skipping convergence check: iter_count ({self._iter_count}) is smaller than "
                    f"convergence_limit_iter ({self._iter_check_history}), so the check window "
                    "could not be filled this fit() call.",
                    ConvergenceWarning, stacklevel=2,
                )

        return self


    def _update_x(self) -> None:
        """
        Method that updates x
        """

        # Default unimplemented - implemented in child classes


    def _enforce_positivity_x(self) -> None:
        """
        Enforce positivity on x_hat using truncated normal [0,+inf)
        """

        # Save sigma_x_hat in case of positivity correction
        self.sigma_x_hat_prep = self.sigma_x_hat

        # Translate to moments of truncated normal [0,+inf]
        pos_x_hat, pos_xxT_hat_est = model_utils.normalToPositive(self.x_hat.reshape(-1), np.diag(self.sigma_x_hat))

        # Reshape results
        self.x_hat = pos_x_hat.reshape(-1,1)
        self.sigma_x_hat = pos_xxT_hat_est.reshape(-1,1) - self.x_hat**2
        self.sigma_x_hat = np.diag(self.sigma_x_hat.reshape(-1))

        # Calculate second moment
        self.xxT_hat = np.outer(self.x_hat,self.x_hat) + self.sigma_x_hat


    def _positivity_sigma_correction(self) -> None:
        """
        Correct for sigma in positivity estimation
        """

        self.xxT_hat = model_utils.positivitySigmaCorrection(self.x_hat, self.sigma_x_hat, self.sigma_x_hat_prep)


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


    def _convergence_hist(self) -> None:
        """
        Historization for convergence.

        Accumulates the L1 movement of x_hat, omega_hat and diag(V_hat) between consecutive
        iterations of the check window instead of storing every snapshot. This keeps memory
        use independent of convergence_limit_iter, and (unlike comparing aggregate norms
        snapshot-to-snapshot) still detects components that trade places with each other
        without changing an aggregate sum/mean.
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

        # V_hat tracks per-component uncertainty (precision)
        # judged on average change
        V_now = np.diag(self.V_hat)
        if self._convergence_V_prev is not None:
            self._convergence_V_movement += np.mean(np.abs(V_now - self._convergence_V_prev))
        self._convergence_V_prev = V_now.copy()
