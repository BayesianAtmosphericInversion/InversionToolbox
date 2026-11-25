"""
Optimisation model interface (OptimisationModelUserInterface) for point-estimate models.
Check the class description for more details.
"""

from abc import ABC, abstractmethod
from typing import Self

import numpy as np

from inversion_toolbox.models.model_user_interface import ModelUserInterface


class OptimisationModelUserInterface(ModelUserInterface, ABC):
    """
    Abstract class for point-estimate models fitted via iterative optimisation
    (e.g. gradient descent on a regularized loss), as opposed to Bayesian inference.

    Unlike BayesianModelUserInterface, these models produce a single point estimate
    of x by minimizing a loss (data term plus optional penalty terms) rather than
    through conjugate-Bayesian moment updates. There is therefore no posterior
    covariance (sigma_x) or noise-precision estimate (omega_hat) -- _fitted_values()
    should return only point estimates.

    Example use case: blind deconvolution -- see
    models/optimisation/general_optimisation_x.py (and its PAMILTSource subclass) for
    the x-update half of this interface, ported from
    blinddeconv_mex/ETEX_PAMILT_clean.m -> projected_am/blind_pam_test_dxw_v6.m.
    The kernel/correction half (h_hat) is not part of this interface at all --
    see models/bias_corr/optimisation_bias_corr/optimisation_bilinear.py, whose
    OptimisationBilinear family wraps an OptimisationModelUserInterface inner model
    the same way BayesianBilinear wraps a BayesianModelUserInterface one.

    fit(), predict() and _fitted_values() are abstract; the update hooks
    (_init_update, _update_x) are implemented in the models.
    """

    def __init__(self, iter_count: int = 100,
                 positivity: bool = False,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 show_progress: bool = True) -> None:
        """
        Initialization of interface. Parameters influence fit.

        Parameters
        ----------
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 100.
        positivity : bool, optional
            Whether or not to enforce positivity on x via a hard projection
            (x = x * (x>0)) -- NOT the truncated-normal-moment approach used by
            BayesianModelUserInterface.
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
            Must be at lower or equal than iter_count.
            The default is 20.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is True.
        """

        super().__init__(iter_count=iter_count,
                          generate_history=generate_history,
                          show_progress=show_progress)

        self._positivity = positivity

        # Wired up in GeneralOptimisationX (fit()/_convergence_hist()/_convergence_check()),
        # reusing BayesianModelUserInterface's cumulative-L1-movement-over-a-window approach
        # for consistency. This only warns at the end of fit() -- it never stops the loop
        # early; see GeneralOptimisationX's separate early_stop_flag for that.
        self._flag_check_convergence = flag_check_convergence
        self._iter_check_history = convergence_limit_iter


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

        # Default unimplemented - implemented in child classes


    def _update_x(self) -> None:
        """
        Optimisation step on x (e.g. a gradient step on a regularized loss),
        followed by a positivity projection when self._positivity is set.
        """

        # Default unimplemented - implemented in child classes


    @abstractmethod
    def _fitted_values(self) -> tuple:
        """
        Getter for fitted values. To be implemented in child classes.

        Point-estimate models return only the fitted point estimate(s) -- no
        covariance or noise-precision term is available.
        """

        raise NotImplementedError


    @abstractmethod
    def fit(self, y: np.ndarray, M: np.ndarray) -> Self:
        """
        Main loop of the algorithm. To be implemented in child classes.

        Parameters
        ----------
        y : np.array, (p,)
            measurements, assumed: y = Mx + epsilon.
        M : np.array, (p,n)
            SRS matrix (matrix of linear system).
        """

        raise NotImplementedError


    @abstractmethod
    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Method used to predict using the fitted point estimate of x.
        Unlike BayesianModelUserInterface.predict(), there is no covariance to
        derive a std-dev band from.

        Parameters
        ----------
        M : np.array, (p, n)
            SRS matrix to predict upon.
            Matrix must match at least with n to the matrix model was fitted upon.

        Returns
        -------
        y_hat : np.array, (p,)
            Prediction of y.
        """

        raise NotImplementedError
