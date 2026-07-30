from typing import Self

import numpy as np
from tqdm import tqdm

import models.modelUtils as modelUtils
from models.GeneralDeconvModel import OptimizationModelUserInterface


class GeneralOptimizationX(OptimizationModelUserInterface):
    """
    General base for point-estimate x-only optimization models: iterative
    gradient descent on x given a fixed system matrix M.

    This, unlike Bayesian models, return only a point-estimate x_hat.
    """

    def __init__(self, lambda_tv: float | None = None,
                 iter_count: int = 10_000,
                 positivity: bool = True,
                 generate_history: bool = True,
                 early_stop_flag: bool = False,
                 show_progress: bool = False,
                 adaptive_step: bool = True,
                 x_tol: float = 1e-4,
                 step_scale_x: float = 1e-3) -> None:
        """
        Initialization of the model. Mainly prior/regularization params are saved and
        modifications to fit.

        Parameters
        ----------
        lambda_tv : float or None, optional
            Regularization parameter lambda. If set to None (the default),
            it is auto-selected once per fit() call via Generalized Cross-Validation on M.
            The default is None.
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default value was chosen to match PAMILT's algorithm defaults via call:
                PAMILT_correction(model_inner=LassoTV_x(...),...).
            The default is 1.
        positivity : bool, optional
            Whether or not to enforce positivity on x via a hard projection.
            The default is True.
        generate_history : bool, optional
            Whether or not to track history.
            The default is True.
        early_stop_flag : bool, optional
            Whether to stop early once x_tol is reached.
            The default is False.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is False.
        adaptive_step : bool, optional
            Whether the gradient-descent step size is renormalized each
            iteration by the current gradient's magnitude
            (step = step_scale_x/max(|grad|)).
            If False, a fixed step size (unnormalized step_scale_x) is used.
            The default is True.
        x_tol : float, optional
            Relative-change tolerance on x_hat used for early stopping.
            The default is 1e-4.
        step_scale_x : float, optional
            Scale factor for the gradient-descent step size on x_hat.
            The default is 1e-3.
        """

        super().__init__(iter_count=iter_count,
                          positivity=positivity,
                          generate_history=generate_history,
                          flag_check_convergence=early_stop_flag,
                          convergence_limit_iter=1,
                          show_progress=show_progress)

        self.lambda_tv = lambda_tv
        self._lambda_tv_requested = lambda_tv

        self._adaptive_step = adaptive_step
        self._x_tol = x_tol
        self._step_scale_x = step_scale_x

        self.y, self.M = None, None
        self.p, self.m = None, None
        self.x_hat = None
        self.MTM = None
        self.xxT_hat = None
        self._fit_iter = -1


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Init before update. Sets up x_hat (zero vector) before optimization
        starts, and (re-)selects lambda_tv via GCV if it was requested as None.

        Parameters
        ----------
        y : np.array, (p,)
            vector of measurements.
        M : np.array, (p,m)
            SRS matrix of system.
        """

        self.y = np.array(y).reshape(-1)
        self.M = np.array(M)
        self.p, self.m = M.shape

        if self._lambda_tv_requested is None:
            # Default GCV selection by original author
            U, s = modelUtils.csvd(self.M)
            self.lambda_tv = modelUtils.gcv(U, s, self.y)
        else:
            self.lambda_tv = self._lambda_tv_requested

        self.x_hat = np.zeros(self.m)
        # -1 so the loop's pre-increment counts iter correctly
        self._fit_iter = -1


    def _init_bilinear_prep(self, M: np.ndarray, MTM: np.ndarray | None = None,
                            omega_hat: float | None = None) -> None:
        """
        Additional init part for bilinear model.
        To be fully compatible, model needs to take in matrix M, MTM and omega_hat.
        As optimization-based methods don't have omega_hat, it is discarded.

        Parameters
        ----------
        M : np.array, (p,m)
            SRS matrix of system (current outer-loop-corrected matrix).
        MTM : np.array, (m,m), optional
            Second moment of M. If None, calculated by M.T @ M.
            The default is None.
        omega_hat : double, optional
            Precision term for compatibility with Bayesian models.
            The default is None.
        """

        self.M = M
        self.p, self.m = self.M.shape

        self.MTM = MTM
        if self.MTM is None:
            self.MTM = self.M.T @ self.M


    def _fittedValues(self) -> tuple[np.ndarray, np.ndarray, None]:
        """
        Getter for fitted values: x_hat, sigma_x_hat, omega_hat.

        sigma_x_hat and omega_hat are fixed placeholders (a zero matrix and
        None), not real estimates. sigma_x_hat is (m,m), not (m,), so that
        consumers expecting a real covariance matrix (e.g.
        BayesianBilinearModelUserInterface.predict()'s np.diag(sigma_x), which
        EXTRACTS a diagonal and needs a 2D input, rather than np.diag's other
        behaviour of CONSTRUCTING a diagonal matrix from a 1D input) get the
        right shape back rather than a silently-wrong one.

        Returns
        -------
        x_hat : np.array, (m,)
            Estimated release profile (point estimate).
        sigma_x_hat : np.array, (m,m)
            Fixed zero placeholder -- not a real covariance.
        omega_hat : None
            Always None -- this model has no noise-precision estimate.
        """

        return self.x_hat, np.zeros((self.m, self.m)), None


    def fit(self, y: np.ndarray, M: np.ndarray, MTM: np.ndarray | None = None,
            omega_hat: float | None = None, skip_standard_init: bool = False) -> Self:
        """
        Main loop of the algorithm: repeated gradient steps on x_hat.

        Parameters
        ----------
        y : np.array, (p,)
            measurements, assumed: y = M*x + epsilon.
        M : np.array, (p,m)
            SRS matrix (matrix of linear system).
        MTM : np.array, (m,m), optional
            Second moment of M. If None, calculated by M.T @ M.
            The default is None.
        omega_hat : double, optional
            Accepted for BayesianModelUseInterface.fit() signature
            compatibility.
            The default is None.
        skip_standard_init : bool, optional
            Whether to skip the standard init (resetting x_hat to zero and
            re-running GCV if lambda_tv was requested as None).
            Used for the inner-model role for bias_corr.
            The default is False.
        """

        if not skip_standard_init:
            self._init_update(y, M)
        self._init_bilinear_prep(M, MTM=MTM, omega_hat=omega_hat)

        if self._generate_history:
            self._init_history()

        for iter_i in tqdm(range(self._iter_count), disable=not self._show_progress, desc="Fitting"):
            self._fit_iter += 1
            x_prev = self.x_hat

            self._update_x()

            if self._generate_history:
                self._update_history()

            if self._flag_check_convergence and iter_i > 1:
                x_rel_change = np.linalg.norm(self.x_hat - x_prev) / np.linalg.norm(x_prev)
                if x_rel_change <= self._x_tol:
                    break

        # For bilinear-wrapper compatibility
        self.xxT_hat = np.outer(self.x_hat, self.x_hat)

        if self._generate_history:
            self._history = self.history
        self._fitted = True

        return self


    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Predict y using the fitted point estimate of x_hat (M @ x_hat). Unlike
        BayesianModelUseInterface.predict(), there is no covariance to derive a
        std-dev from.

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

        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        return M @ self.x_hat


    def _init_history(self) -> None:
        """
        Init tracking of history for the model.
        """

        self.history = {"x_hat": []}


    def _update_history(self) -> None:
        """
        Update history.
        """

        self.history["x_hat"].append(self.x_hat.copy())
