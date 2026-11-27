"""
Elastic Gaussian Process bilinear model (ElasticGPBilinearModel): bias correction using Gaussian Process priors.
Check the class description for more details.
"""

import warnings
from typing import Self

import numpy as np

from inversion_toolbox.models.general_model import BayesianModelUserInterface, ConvergenceWarning
from inversion_toolbox.models.bias_corr.bayesian_bias_corr.bayesian_bilinear import BayesianBilinear
from inversion_toolbox.models.model_utils import distanceMatrix, MinMaxScaler


class ElasticGPBilinearModel(BayesianBilinear):
    """
    Implementation of a bilinear model utilizing Gaussian Process prior bias correction
    Presented in (DOI): https://doi.org/10.1016/j.jhazmat.2026.141523

    Uses 3 correctional matricies (h,v,t) and Gaussian prior for them.

    Attributes
    ----------
    x_hat : np.ndarray, (n, 1)
        Posterior mean of x, taken from model_inner after each outer iteration.
    sigma_x_hat : np.ndarray, (n, n)
        Posterior covariance of x, taken from model_inner.
    xxT_hat : np.ndarray, (n, n)
        Posterior second moment of x, E[x x^T], taken from model_inner.
    omega_hat : float
        Posterior mean of omega, the precision (inverse variance) of the measurement
        noise, updated by the bias-correction step using M_tilde.
    hh_hat, hv_hat, ht_hat : np.ndarray, (p, 1)
        Posterior mean of the bias-correction coefficients of each measurement, in
        normalized units. getRealFittedBiasCorrections() returns them multiplied by shvt.
    diag_hhhh_hat, diag_hvhv_hat, diag_htht_hat : np.ndarray, (p,)
        Diagonal of the posterior second moment of the bias-correction coefficients.
    bias_corr : tuple of 3 np.ndarray, each (p,)
        (hh_hat, hv_hat, ht_hat) as flat vectors, as returned by getFittedValues().
    HhMh_hat, HvMv_hat, HtMt_hat : np.ndarray, (p, n)
        Correction terms diag(h) Mh, diag(h) Mv and diag(h) Mt added to M.
    M_tilde : np.ndarray, (p, n)
        Corrected SRS matrix, M + HhMh_hat + HvMv_hat + HtMt_hat.
    MTM_tilde : np.ndarray, (n, n)
        Second moment of M_tilde, passed to model_inner as MTM.
    Kh, Kv, Kt : np.ndarray, (p, p)
        Gaussian Process prior covariance (RBF kernel) of the bias-correction
        coefficients of each axis.
    history : dict or None
        Per-iteration x_hat, omega_hat, maximum absolute normalized correction
        ("max_normalized_h") and mean squared error of the fit ("MSE"), filled by
        fit() when generate_history=True. Read it with getHistory().
    """

    def __init__(self, model_inner: BayesianModelUserInterface, l_h: float, l_v: float, l_t: float,
                 sig_h: float, sig_v: float, sig_t: float,
                 iter_count: int = 100, reduced_iter_count_IM: int | None = 1,
                 generate_history: bool = True, theta_0: float = 1e-10, rho_0: float = 1e-10,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 show_progress: bool = True,
                 reduced_warmup_IM: int | None = 50) -> None:
        """
        Initialization of the model.
        Mainly prior params are saved and modifications to fit.

        Parameters
        ----------
        model_inner : BayesianModelUserInterface
            model used in fit method.
            For Gibbs inner model, please do not forget to change defaults appropriately
            (reduced_iter_count_IM must stay larger than reduced_warmup_IM).
        l_h : float
            Horizontal length-scale in degrees. Must be positive.
        l_v : float
            Vertical length-scale in degrees. Must be positive.
        l_t : float
            Time length-scale in degrees. Must be positive.
        sig_h : float
            Horizontal output-scale. Must be positive.
        sig_v : float
            Vertical output-scale. Must be positive.
        sig_t : float
            Time output-scale. Must be positive.
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 100.
        reduced_iter_count_IM : int or None, optional
            None = does no reduction.
            int = sets value of iter_count in model_inner to the value passed (after first iteration).
            The default is 1.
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
        reduced_warmup_IM : int or None, optional
            None = does no reduction (compatible with models without warmup).
            int = sets value of warmup in model_inner to the value passed (after first iteration).
            Set this parameter to non-None value only for Gibbs inner model.
            The default is 50.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is True.
        """

        # Init the basic structure of a model
        super().__init__(model_inner, iter_count=iter_count, reduced_iter_count_IM=reduced_iter_count_IM,
                     generate_history = generate_history,
                     flag_check_convergence=flag_check_convergence, convergence_limit_iter=convergence_limit_iter,
                     correct_positivity_sigma = False,
                     show_progress=show_progress, reduced_warmup_IM = reduced_warmup_IM )

        # set lengthscales
        if (l_h <= 0.0) or (l_v <= 0.0) or (l_t <= 0.0):
            raise ValueError("Length-scale must be positive!")
        self.lengthscales = np.array([l_h, l_v, l_t])   # real length-scales
        self._ls = None                                 # normalized length-scales

        # set outputscales
        if (sig_h <= 0.0) or (sig_v <= 0.0) or (sig_t <= 0.0):
            raise ValueError("Output-scale must be positive!")
        self.outputscales = np.array([sig_h, sig_v, sig_t])

        # prior values for omega update
        self.theta_0 = theta_0
        self.rho_0 = rho_0

        # prepare model specific convergence checks
        self._convergence_maxh = [None] * self._iter_check_history
        self._convergence_mse = [None] * self._iter_check_history

        # Measurement coordinates and grid spacing passed to fit()
        self._train_coordinates = None
        self._shvt = None
        # Scaled coordinates, distances and GP prior covariances (set in _init_update)
        self._hv_scaler = None
        self._time_scaler = None
        self._train_X = None
        self.dist_mat = None
        self.expHalfNegDistmat = None
        self.mask = None
        self.Kh, self.Kv, self.Kt = None, None, None
        # Diagonals of the second moments of the corrections (set in the H updates)
        self.diag_hhhh_hat, self.diag_hvhv_hat, self.diag_htht_hat = None, None, None


    def _reset_convergence_state(self) -> None:
        """
        Reset convergence-tracking buffers, including the GP-specific max-shift/MSE history,
        so that a fit() call is judged only on its own iteration history.
        """

        super()._reset_convergence_state()
        self._convergence_maxh = [None] * self._iter_check_history
        self._convergence_mse = [None] * self._iter_check_history


    def fit(self, y: np.ndarray, M: np.ndarray, Mh: np.ndarray, Mv: np.ndarray, Mt: np.ndarray,
            train_coordinates: np.ndarray, shvt: np.ndarray) -> Self:
        """
        Fit model on data: alternates fitting model_inner (the Bayesian x-update)
        with the subclass's own spatiotemporal correction update.

        Parameters
        ----------
        y : np.ndarray, (p,)
            Vector of measurements.
        M : np.ndarray, (p,n)
            Data SRS matrix.
        Mh : np.ndarray, (p,n)
            Horizontal SRS matrix of system.
        Mv : np.ndarray, (p,n)
            Vertical SRS matrix of system.
        Mt : np.ndarray, (p,n)
            Time SRS matrix of system.
        train_coordinates : np.ndarray, (p, 4)
            Contains coordinates of measurements: longitude, latitude, start of measurement, end of measurement by columns.
        shvt : np.ndarray, (3,)
            Distances to neighbours on a grid, (s_h, s_v, s_t).

        Returns
        -------
        self
        """

        self._train_coordinates = train_coordinates
        self._shvt = shvt
        return super().fit(y, M, Mh, Mv, Mt)


    def _init_update(self, y: np.ndarray, M: np.ndarray, Mh: np.ndarray, Mv: np.ndarray, Mt: np.ndarray) -> None:
        """
        Init before update. Sets up variables before optimisation starts.
        Split from init as this requires y and all M matrices.

        For ElasticGPBilinearModel:
            initializes the posterior mean corrections and bias corrections
            rescales measurement coordinates with MinMaxScaler
            converts the real length scales to normalised ones
            computes the distance matrix to compute kernels Kh, Kv, Kt

        Reads train_coordinates from self._train_coordinates,
        stashed by fit() just before this is called.

        Raises
        ------
        ValueError
            Raised if _train_coordinates does not have 4 columns.
            Raised if any time interval in _train_coordinates is a point interval (end <= start).

        Parameters
        ----------
        y : np.ndarray, (p,)
            Vector of measurements.
        M : np.ndarray, (p,n)
            SRS matrix of system.
        Mh : np.ndarray, (p,n)
            Horizontal SRS matrix of system.
        Mv : np.ndarray, (p,n)
            Vertical SRS matrix of system.
        Mt : np.ndarray, (p,n)
            Time SRS matrix of system.
        """

        # Init basic update
        super()._init_update(y, M, Mh, Mv, Mt)

        # Init rest
        self.HhMh_hat = np.zeros_like(Mh)
        self.HvMv_hat = np.zeros_like(Mv)
        self.HtMt_hat = np.zeros_like(Mt)

        self.bias_corr = (np.zeros(self.p),
                          np.zeros(self.p),
                          np.zeros(self.p))

        train_coordinates = self._train_coordinates
        if train_coordinates.shape[1] != 4:
            raise ValueError("Wrong shape of coordinates!")
        if np.any(train_coordinates[:,3] <= train_coordinates[:,2]):
            raise ValueError("Time intervals of measurements must be non-point intervals [a, b] with b > a!")

        # Normalize input to [0, 1]
        self._hv_scaler = MinMaxScaler() # scalar of longitude and latitude
        _hv = self._hv_scaler.fit_transform(train_coordinates[:,0:2]) # scale longitude and latitude separately
        self._time_scaler = MinMaxScaler() # scalar of time intervals
        _time = self._time_scaler.fit_transform(train_coordinates[:,2:4].reshape(-1, 1))
        _time = _time.reshape(-1,2) # back to interval shape
        self._train_X = np.concatenate((_hv, _time), axis=1)
        self.dist_mat = distanceMatrix(self._train_X, self._train_X)
        self.expHalfNegDistmat = np.exp(-self.dist_mat/2)
        self._ls = np.zeros((3))
        self._ls[:2] = self.lengthscales[:2]/self._hv_scaler.data_range_
        self._ls[2] = self.lengthscales[2]/self._time_scaler.data_range_[0]
        self.mask = np.eye(y.shape[0])
        self.Kh = self.priorCovMatH()
        self.Kv = self.priorCovMatV()
        self.Kt = self.priorCovMatT()


    def _update_Mtilde(self) -> None:
        # First moment
        self.M_tilde = self.M + self.HhMh_hat + self.HvMv_hat + self.HtMt_hat

        # Second moment
        self.MTM_tilde  = self.M.T @ (self.M + self.HhMh_hat + self.HvMv_hat + self.HtMt_hat)
        self.MTM_tilde += self.HhMh_hat.T @ (self.M + self.HvMv_hat + self.HtMt_hat)
        self.MTM_tilde += self.HvMv_hat.T @ (self.M + self.HhMh_hat + self.HtMt_hat)
        self.MTM_tilde += self.HtMt_hat.T @ (self.M + self.HhMh_hat + self.HvMv_hat)
        self.MTM_tilde += (self.Mh.T * self.diag_hhhh_hat[np.newaxis, :]) @ self.Mh \
                        + (self.Mv.T * self.diag_hvhv_hat[np.newaxis, :]) @ self.Mv \
                        + (self.Mt.T * self.diag_htht_hat[np.newaxis, :]) @ self.Mt


    def _update_omega(self) -> None:
        theta = self.theta_0 + self.p / 2
        rho = self.rho_0 + 0.5 * (
            (self.y.T @ self.y).squeeze()
            - 2 * (self.y.T @ self.M_tilde @ self.x_hat).squeeze()
            + np.trace(self.xxT_hat @ self.MTM_tilde)
        )
        self.omega_hat = (theta / rho).squeeze()


    def _prior_rbf_mat_generic(self, l: float, s: float, exp_half_neg_distance_matrix: np.ndarray) -> np.ndarray:
        """
        Compute the RBF kernel matrix for given length scale, output scale and exp(-distance/2) matrix.

        Parameters
        ----------
        l : float
            Length scale of the GP prior.
        s : float
            Output scale of the GP prior.
        exp_half_neg_distance_matrix : np.ndarray, (n1, n2)
            Matrix of exp(-distance/2) values.

        Returns
        -------
        np.ndarray, (n1, n2)
            RBF kernel matrix.
        """

        return s*(exp_half_neg_distance_matrix**(1/(l**2)))


    def _prior_cov_mat_generic(self, l: float, s: float) -> np.ndarray:
        """
        Compute the prior covariance matrix for given length scale and output scale.

        Parameters
        ----------
        l : float
            Length scale of the GP prior.
        s : float
            Output scale of the GP prior.

        Returns
        -------
        np.ndarray, (p,p)
            Prior covariance matrix.
        """

        return self._prior_rbf_mat_generic(l, s, self.expHalfNegDistmat)


    def priorCovMatH(self) -> np.ndarray:
        """
        Compute the prior covariance matrix for the horizontal bias correction.

        Returns
        -------
        Kh : np.ndarray, (p,p)
            Prior covariance matrix of horizontal corrections.
        """

        return self._prior_cov_mat_generic(self._ls[0], self.outputscales[0])


    def priorCovMatV(self) -> np.ndarray:
        """
        Compute the prior covariance matrix for the vertical bias correction.

        Returns
        -------
        Kv : np.ndarray, (p,p)
            Prior covariance matrix of vertical corrections.
        """

        return self._prior_cov_mat_generic(self._ls[1], self.outputscales[1])


    def priorCovMatT(self) -> np.ndarray:
        """
        Compute the prior covariance matrix for the temporal bias correction.

        Returns
        -------
        Kt : np.ndarray, (p,p)
            Prior covariance matrix of temporal corrections.
        """

        return self._prior_cov_mat_generic(self._ls[2], self.outputscales[2])


    def _update_Sigma_generic(self, M_actual: np.ndarray, Sigma_prior: np.ndarray) -> np.ndarray:
        """
        Update the posterior covariance matrix for the bias correction.

        Parameters
        ----------
        M_actual : np.ndarray, (p, n)
            Matrix of SRS differences corresponding to the axis of bias correction.
        Sigma_prior : np.ndarray, (p, p)
            Prior covariance matrix of corresponding axis of bias correction.

        Returns
        -------
        Sigma_posterior : np.ndarray, (p, p)
            Posterior covariance matrix of corresponding axis of bias correction.
        """

        quad_term = (M_actual @ (self.xxT_hat) @ M_actual.T)*self.mask
        quad_Kxx = self.omega_hat*quad_term @ Sigma_prior
        Sigma_posterior = Sigma_prior - Sigma_prior @ np.linalg.solve(self.mask + quad_Kxx + 1e-8 * self.mask,
                                                                       quad_Kxx)

        return Sigma_posterior


    def _update_mu_generic(self, M_actual: np.ndarray, HM1: np.ndarray, HM2: np.ndarray,
                          Sigma_posterior: np.ndarray) -> np.ndarray:
        """
        Update the posterior mean for the bias correction.

        Parameters
        ----------
        M_actual : np.ndarray, (p, n)
            Matrix of SRS differences corresponding to the axis of bias correction.
        HM1 : np.ndarray, (p, n)
            HM_hat of first different axis than the one being updated.
        HM2 : np.ndarray, (p, n)
            HM_hat of second different axis than the one being updated.
        Sigma_posterior : np.ndarray, (p, p)
            Posterior covariance matrix of corresponding axis of bias correction.

        Returns
        -------
        mu_posterior : np.ndarray, (p, 1)
            Posterior mean of corresponding axis of bias correction.
        """

        fo_term = (M_actual @ self.x_hat) * self.y
        L = self.M + HM1 + HM2
        quad_terms = M_actual @ self.xxT_hat @ L.T
        mu_posterior = Sigma_posterior @ (fo_term - np.diag(quad_terms)[:, None]) * self.omega_hat

        return mu_posterior


    def _update_H_generic(self, M_actual: np.ndarray, HM1: np.ndarray, HM2: np.ndarray,
                         Sigma_prior: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Complete update of one bias correction axis.

        Parameters
        ----------
        M_actual : np.ndarray, (p, n)
            Matrix of SRS differences corresponding to the axis of bias correction.
        HM1 : np.ndarray, (p, n)
            HM_hat of first different axis than the one being updated.
        HM2 : np.ndarray, (p, n)
            HM_hat of second different axis than the one being updated.
        Sigma_prior : np.ndarray, (p, p)
            Prior covariance matrix of corresponding axis of bias correction.

        Returns
        -------
        mu_posterior : np.ndarray, (p, 1)
            Posterior mean of corresponding axis of bias correction.
        diag_mumuT : np.ndarray, (p,)
            Diagonal of the second moment of the bias correction.
        HM : np.ndarray, (p, n)
            HM_hat of the updated axis.
        """

        Sigma_posterior = self._update_Sigma_generic(M_actual, Sigma_prior)
        mu_posterior = self._update_mu_generic(M_actual, HM1, HM2, Sigma_posterior)
        diag_mumuT = mu_posterior.ravel()**2 + np.diag(Sigma_posterior)
        HM = mu_posterior.reshape(-1, 1) * M_actual

        return mu_posterior, diag_mumuT, HM


    def _update_Ht(self) -> None:
        """
        Update the temporal bias correction.
        """

        self.ht_hat, self.diag_htht_hat, self.HtMt_hat = self._update_H_generic(self.Mt, self.HvMv_hat, self.HhMh_hat, self.Kt)


    def _update_Hv(self) -> None:
        """
        Update the vertical bias correction.
        """

        self.hv_hat, self.diag_hvhv_hat, self.HvMv_hat = self._update_H_generic(self.Mv, self.HtMt_hat, self.HhMh_hat, self.Kv)


    def _update_Hh(self) -> None:
        """
        Update the horizontal bias correction.
        """

        self.hh_hat, self.diag_hhhh_hat, self.HhMh_hat = self._update_H_generic(self.Mh, self.HvMv_hat, self.HtMt_hat, self.Kh)


    def _fit_bias_corr(self) -> None:
        """
        Perform one iteration of the bias-correction fit.

        Updates omega_hat, then the three bias-correction directions (Hh, Hv,
        Ht) via _update_Hh/_update_Hv/_update_Ht.
        """

        # update omega
        self._update_omega()

        # update Hh
        self._update_Hh()
        # update Hv
        self._update_Hv()
        # update Ht
        self._update_Ht()

        # update Mtilde
        self._update_Mtilde()

        # save used bias corrections and prep new ones
        self.bias_corr = (self.hh_hat.reshape(-1),
                             self.hv_hat.reshape(-1),
                             self.ht_hat.reshape(-1))


    def getRealFittedBiasCorrections(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get the bias correction in the real scale.
        """

        hh_scaled = self.hh_hat.reshape(-1)*self._shvt[0]
        hv_scaled = self.hv_hat.reshape(-1)*self._shvt[1]
        ht_scaled = self.ht_hat.reshape(-1)*self._shvt[2]

        return (hh_scaled, hv_scaled, ht_scaled)


    def _init_history(self) -> None:
        """
        Init tracking of history
        """

        # Default implementation tracks: x_hat + omega_hat
        self.history = {"x_hat": [], "omega_hat": [], "max_normalized_h": [], "MSE": []}


    def _update_history(self) -> None:
        """
        Update history
        """

        # Default implementation tracks: x_hat + omega_hat
        self.history["x_hat"].append(self.x_hat.reshape(-1))
        self.history["omega_hat"].append(self.omega_hat)
        self.history["max_normalized_h"].append(np.abs(self.bias_corr).max())
        mse = np.mean((self.y - self.M_tilde @ self.x_hat)**2)
        self.history["MSE"].append(mse)


    def _convergence_hist(self) -> None:
        """
        Historization for convergence
        """

        super()._convergence_hist()

        self._convergence_maxh[self._iter_convergence] = np.abs(self.bias_corr).max()
        self._convergence_mse[self._iter_convergence] = np.mean((self.y - self.M_tilde @ self.x_hat)**2)


    def _convergence_check(self) -> None:
        """
        Check convergence based on history.
        Default implementation checks convergence of x_hat and omega_hat.
        """

        converged_maxh = True
        converged_mse = True
        super()._convergence_check()

        for i in range(1,self._iter_check_history):
            true_index = (i+self._iter_convergence)%self._iter_check_history

            # Check maxh
            valRelative = self._convergence_maxh[true_index]/self._convergence_maxh[self._iter_convergence]
            if valRelative > 1:
                valRelative = 1/valRelative
            if 1-valRelative > self._allowed_deviance_norm_x:
                converged_maxh = False

            # Check mse
            valRelative = self._convergence_mse[true_index]/self._convergence_mse[self._iter_convergence]
            if valRelative > 1:
                valRelative = 1/valRelative
            if 1-valRelative > self._allowed_deviance_norm_x:
                converged_mse = False

        if not converged_maxh:
            warnings.warn("Not converged on max of normalized shift. (Difference larger than 1%.)", ConvergenceWarning,stacklevel=3)
        if not converged_mse:
            warnings.warn("Not converged on MSE. (Difference larger than 1%.)", ConvergenceWarning,stacklevel=3)


    def preparePredictionCoordinates(self, start_lon: float, start_lat: float, end_lon: float,
                                       end_lat: float, time_int: np.ndarray,
                                       stepsize: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Creates the real and normalized coordinates of the new points.

        Parameters
        ----------
        start_lon : float
            start of the prediction grid in longitude.
        start_lat : float
            start of the prediction grid in latitude.
        end_lon : float
            end of the prediction grid in longitude.
        end_lat : float
            end of the prediction grid in latitude.
        time_int : np.ndarray, (n, 2)
            time intervals for the grid.
        stepsize : float
            stepsize on the spatial grid in degrees.

        Raises
        ------
        ValueError
            Raised if any interval in time_int is a point interval (end <= start).

        Returns
        -------
        x_star : np.ndarray, (n, 4)
            Coordinates of the prediction grid in real units.
        test_X : np.ndarray, (n, 4)
            Normalized coordinates of the prediction grid.
        """

        if np.any(time_int[:,1] <= time_int[:,0]):
            raise ValueError("Time intervals must be non-point intervals [a, b] with b > a!")

        len_times = time_int.shape[0]
        span_lat = end_lat - start_lat
        span_lon = end_lon - start_lon
        steps_lon = int(round((span_lon+stepsize)/stepsize))
        steps_lat = int(round((span_lat+stepsize)/stepsize))
        print(f"{steps_lon} steps in longitude")
        print(f"{steps_lat} steps in latitude")
        grid_lons = np.linspace(start_lon, end_lon, steps_lon)
        grid_lats = np.linspace(start_lat, end_lat, steps_lat)
        ln, lt, tm = np.meshgrid(grid_lons, grid_lats, np.linspace(0, len_times-1, len_times), indexing='ij')
        x_star = np.stack([ln, lt, time_int[tm.astype(int), 0], time_int[tm.astype(int), 1]], axis=-1).reshape(-1, 4)

        # scale the inputs
        X_star = x_star[:, :2]
        X_star = self._hv_scaler.transform(X_star)
        T_star = x_star[:, 2:].reshape(-1, 1)
        T_star = self._time_scaler.transform(T_star)
        test_X = np.concatenate((X_star, T_star.reshape(-1,2)), axis =1)

        return x_star, test_X


    def _predict_bc_one_axis(self, pred_exp_half_neg_distmat: np.ndarray, mu_posterior: np.ndarray,
                            prior_cov_mat: np.ndarray, l: float, s: float) -> np.ndarray:
        """
        Predict bias correction in new locations for one axis from fitted GP.

        Parameters
        ----------
        pred_exp_half_neg_distmat : np.ndarray, (p, p_star)
            Matrix of exp(-distance/2) between training (coordinates of measurements) and prediction points (new coordinates).
        mu_posterior : np.ndarray, (p, 1)
            Posterior mean at training points.
        prior_cov_mat : np.ndarray, (p, p)
            Prior covariance matrix.
        l : float
            Length scale of the GP prior.
        s : float
            Output scale of the GP prior.

        Returns
        -------
        pred_mean : np.ndarray, (p_star, 1)
            Predicted mean at prediction points.
        """

        K_xxs = self._prior_rbf_mat_generic(l, s, pred_exp_half_neg_distmat)

        pred_mean = K_xxs.T @ np.linalg.solve(prior_cov_mat + s*1e-6*self.mask, mu_posterior.reshape(-1, 1))

        return pred_mean


    def predictBc(self, test_X: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray],
                                                       tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Predict bias correction in new locations from fitted GP.

        Parameters
        ----------
        test_X : np.ndarray, (p_star, 4)
            Normalized coordinates of prediction points.

        Returns
        -------
        normalized : tuple of np.ndarray, each (p_star, 1)
            Predicted bias corrections in normalized scale.
        real_scale : tuple of np.ndarray, each (p_star, 1)
            Predicted bias corrections in real scale.
        """

        pred_dist_mat = distanceMatrix(self._train_X, test_X)
        pred_expHalfNegDistmat = np.exp(-pred_dist_mat/2)

        Kh = self.priorCovMatH()
        Kv = self.priorCovMatV()
        Kt = self.priorCovMatT()

        mu_h_xs = self._predict_bc_one_axis(pred_expHalfNegDistmat, self.hh_hat, Kh, self._ls[0], self.outputscales[0])
        mu_v_xs = self._predict_bc_one_axis(pred_expHalfNegDistmat, self.hv_hat, Kv, self._ls[1], self.outputscales[1])
        mu_t_xs = self._predict_bc_one_axis(pred_expHalfNegDistmat, self.ht_hat, Kt, self._ls[2], self.outputscales[2])

        normalized = (mu_h_xs, mu_v_xs, mu_t_xs)
        real_scale = (mu_h_xs*self._shvt[0], mu_v_xs*self._shvt[1], mu_t_xs*self._shvt[2])

        return normalized, real_scale


    def detectLargestCorrections(self, n: int = 3, time_start: float | None = None, time_end: float | None = None,
                                   lon_min: float | None = None, lon_max: float | None = None,
                                   lat_min: float | None = None, lat_max: float | None = None,
                                   normalized: bool = False) -> np.ndarray:
        """
        Detect the measurements with the largest bias corrections.

        Parameters
        ----------
        n : int, optional
            Number of measurements to return.
        time_start : float or None, optional
            Minimum start time of measurements to consider. If None, no minimum is applied.
        time_end : float or None, optional
            Maximum end time of measurements to consider. If None, no maximum is applied.
        lon_min : float or None, optional
            Minimum longitude of measurements to consider. If None, no minimum is applied.
        lon_max : float or None, optional
            Maximum longitude of measurements to consider. If None, no maximum is applied.
        lat_min : float or None, optional
            Minimum latitude of measurements to consider. If None, no minimum is applied.
        lat_max : float or None, optional
            Maximum latitude of measurements to consider. If None, no maximum is applied.
        normalized : bool, optional
            Whether given coordinate range is in normalized values or not.
            If False, the coordinate range is expected in real units and will be normalized internally.
            If True, the coordinate range is expected in normalized units. The default is False.

        Raises
        ------
        ValueError
            If the filters leave fewer than n candidate corrections (3 per remaining measurement).

        Returns
        -------
        np.ndarray, (n,)
             Array of the n measurements with the largest bias corrections. Columns are:
             Measurement index (into the original, unfiltered measurements), Correction axis,
             Longitude, Latitude, Time start, Time end.
        """

        dtype = [
            ("Measurement index", int),
            ("Max normalized shift", float),
            ("Correction axis", "U20"),   # string up to 20 chars
            ("Longitude", float),
            ("Latitude", float),
            ("Time start", float),
            ("Time end", float),
        ]
        arr = np.zeros((n), dtype=dtype)

        if time_start is not None:
            time_start_mask = self._train_X[:,2] >= time_start if normalized else self._train_X[:,2] >= self._time_scaler.transform([[time_start]])[0,0]
        else:
            time_start_mask = np.ones(self._train_X.shape[0], dtype=bool)
        if time_end is not None:
            time_end_mask = self._train_X[:,3] <= time_end if normalized else self._train_X[:,3] <= self._time_scaler.transform([[time_end]])[0,0]
        else:
            time_end_mask = np.ones(self._train_X.shape[0], dtype=bool)
        if lon_min is not None:
            lon_min_mask = self._train_X[:,0] >= lon_min if normalized else self._train_X[:,0] >= self._hv_scaler.transform([[lon_min, 0]])[0,0]
        else:
            lon_min_mask = np.ones(self._train_X.shape[0], dtype=bool)
        if lon_max is not None:
            lon_max_mask = self._train_X[:,0] <= lon_max if normalized else self._train_X[:,0] <= self._hv_scaler.transform([[lon_max, 0]])[0,0]
        else:
            lon_max_mask = np.ones(self._train_X.shape[0], dtype=bool)
        if lat_min is not None:
            lat_min_mask = self._train_X[:,1] >= lat_min if normalized else self._train_X[:,1] >= self._hv_scaler.transform([[0, lat_min]])[0,1]
        else:
            lat_min_mask = np.ones(self._train_X.shape[0], dtype=bool)
        if lat_max is not None:
            lat_max_mask = self._train_X[:,1] <= lat_max if normalized else self._train_X[:,1] <= self._hv_scaler.transform([[0, lat_max]])[0,1]
        else:
            lat_max_mask = np.ones(self._train_X.shape[0], dtype=bool)

        mask = time_start_mask & time_end_mask & lon_min_mask & lon_max_mask & lat_min_mask & lat_max_mask

        # Each measurement left after filtering gives 3 candidate corrections (one per axis)
        n_candidates = 3 * np.count_nonzero(mask)
        if n_candidates < n:
            raise ValueError(f"Filters left only {np.count_nonzero(mask)} measurements ({n_candidates} candidate corrections), "
                             f"fewer than the n={n} requested. Relax the filters or lower n.")

        # Indexes of the filtered measurements in the original (unfiltered) measurement vector
        measurement_indexes = np.flatnonzero(mask)

        bias_corr_mat = np.stack(self.bias_corr).T
        bias_corr_mat = bias_corr_mat[mask,:]

        flat_idx = np.argpartition(np.abs(bias_corr_mat).ravel(), -n)[-n:]
        # as np.argpartition does not guarantee order matches -> sort indexes by values
        flat_idx = flat_idx[np.argsort(np.abs(bias_corr_mat).ravel()[flat_idx])[::-1]]


        rows, cols = np.unravel_index(flat_idx, bias_corr_mat.shape)

        coords_original = self._hv_scaler.inverse_transform(self._train_X[mask, 0:2])
        time_original = self._time_scaler.inverse_transform(self._train_X[mask, 2:4].reshape(-1,1)).reshape(-1,2)

        for i in range(n):
            arr[i] = (measurement_indexes[rows[i]], np.abs(bias_corr_mat)[rows[i], cols[i]],\
                      ["Horizontal", "Vertical", "Temporal"][cols[i]],\
                        coords_original[rows[i], 0], coords_original[rows[i], 1],\
                            time_original[rows[i], 0], time_original[rows[i], 1])

        return arr
