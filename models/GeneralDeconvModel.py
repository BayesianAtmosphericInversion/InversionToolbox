from typing import Self

import numpy as np

from models.ModelUserInterface import ModelUserInterface


class OptimizationModelUserInterface(ModelUserInterface):
    """
    Abstract class for point-estimate models fitted via iterative optimization
    (e.g. gradient descent on a regularized loss), as opposed to Bayesian inference.

    Unlike BayesianModelUseInterface, these models produce a single point estimate
    of x by minimizing a loss (data term plus optional penalty terms) rather than
    through conjugate-Bayesian moment updates. There is therefore no posterior
    covariance (sigma_x) or noise-precision estimate (omega_hat) -- _fittedValues()
    should return only point estimates.

    Example use case: blind deconvolution -- see
    models/optimization/GeneralOptimizationX.py (and its PAMILT_source subclass) for
    the x-update half of this interface, ported from
    blinddeconv_mex/ETEX_PAMILT_clean.m -> projected_am/blind_pam_test_dxw_v6.m.
    The kernel/correction half (k_hat) is not part of this interface at all --
    see models/bias_corr/PAMILT_correction.py, which wraps an
    OptimizationModelUserInterface inner model the same way
    BayesianBilinearModelUserInterface wraps a BayesianModelUseInterface one.

    This class is currently a structural placeholder: the update hooks below are
    unimplemented and only sketch the intended fit loop (see TODO notes).
    Implementation of updates during fit() is done in the models.
    """

    def __init__(self, iter_count: int = 100,
                 positivity: bool = False,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 show_progress: bool = False) -> None:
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
            BayesianModelUseInterface.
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
            Must be at maximum 1 lower than iter_count.
            The default is 20.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is False.
        """

        super().__init__(iter_count=iter_count,
                          generate_history=generate_history,
                          show_progress=show_progress)

        self._positivity = positivity

        # TODO: convergence tracking. Point-estimate models are natural candidates
        # for tracking relative movement of x directly each iteration
        # (norm(x-x_prev)/norm(x_prev), as in blind_pam_test_dxw_v6.m lines 236-260)
        # rather than the cumulative-L1-movement-over-a-window approach used by
        # BayesianModelUseInterface._convergence_hist/_convergence_check. Decide
        # whether to reuse that pattern (it could be promoted onto ModelUserInterface)
        # or implement a relative-norm check here, before wiring
        # flag_check_convergence/convergence_limit_iter through to a fit() loop.
        self._flag_check_convergence = flag_check_convergence
        self._iter_check_history = convergence_limit_iter + 1


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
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

        # Default unimplemented - implemented in child classes
        pass


    def _update_x(self) -> None:
        """
        Optimization step on x (e.g. a gradient step on a regularized loss),
        followed by a positivity projection when self._positivity is set.
        """

        # Default unimplemented - implemented in child classes
        pass


    def _fittedValues(self) -> tuple:
        """
        Getter for fitted values. To be implemented in child classes.

        Point-estimate models return only the fitted point estimate(s) -- no
        covariance or noise-precision term is available.
        """

        # Default unimplemented - implemented in child classes
        pass


    def fit(self, y: np.ndarray, M: np.ndarray) -> Self:
        """
        Main loop of the algorithm. To be implemented in child classes.

        Parameters
        ----------
        y : np.array, (p,)
            measurements, assumed: y = Mx + epsilon.
        M : np.array, (p,m)
            SRS matrix (matrix of linear system).
        """

        # Default unimplemented - implemented in child classes
        pass


    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Method used to predict using the fitted point estimate of x.
        Unlike BayesianModelUseInterface.predict(), there is no covariance to
        derive a std-dev band from.

        Parameters
        ----------
        M : np.array, (p, m)
            SRS matrix to predict upon.
            Matrix must match at least with m to the matrix model was fitted upon.

        Returns
        -------
        y_hat : np.array, (p,)
            Prediction of y.
        """

        # Default unimplemented - implemented in child classes
        pass
