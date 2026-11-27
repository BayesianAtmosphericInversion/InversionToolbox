"""
Elastic bilinear model (ElasticBilinearModel): bias correction with spatial (H/V) and temporal correction matrices.
Check the class description for more details.
"""

import warnings
from typing import Literal

import numpy as np

from inversion_toolbox.models import model_utils
from inversion_toolbox.models.general_model import BayesianModelUserInterface
from inversion_toolbox.models.bias_corr.bayesian_bias_corr.bayesian_bilinear import BayesianBilinear


class ElasticBilinearModel(BayesianBilinear):
    """
    Implementation of a bilinear model utilizing bias correction
    Presented in (DOI): https://doi.org/10.1016/j.jhazmat.2021.127776

    Uses 3 correctional matricies (h,v,t) and general lower diagonal L matricies to correct for them.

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
        Posterior mean of the bias-correction coefficients of each measurement,
        truncated to [-range_interval_constant, +range_interval_constant].
    sigma_h_hat, sigma_v_hat, sigma_t_hat : np.ndarray, (p, 1)
        Posterior variance of each bias-correction coefficient.
    hhhh_hat, hvhv_hat, htht_hat : np.ndarray, (p, p)
        Posterior second moment of the bias-correction coefficients, E[h h^T].
    bias_corr : tuple of 3 np.ndarray, each (p,)
        (hh_hat, hv_hat, ht_hat) as flat vectors, as returned by getFittedValues().
    HhMh_hat, HvMv_hat, HtMt_hat : np.ndarray, (p, n)
        Correction terms diag(h) Mh, diag(h) Mv and diag(h) Mt added to M.
    M_tilde : np.ndarray, (p, n)
        Corrected SRS matrix, M + HhMh_hat + HvMv_hat + HtMt_hat.
    MTM_tilde : np.ndarray, (n, n)
        Second moment of M_tilde, passed to model_inner as MTM.
    Lh_hat, Lv_hat, Lt_hat : np.ndarray, (p, p)
        Posterior mean of the lower triangular matrix L, with ones on the diagonal
        and active elements given by index_L.
    arr_sigma_Lh_j_hat, arr_sigma_Lv_j_hat, arr_sigma_Lt_j_hat : list of np.ndarray
        Posterior covariance of the active elements of column j of L, one entry
        per column j = 0, ..., p-2.
    psih_hat, psiv_hat, psit_hat : np.ndarray, (p, p)
        Posterior mean of the precision of each active element of L (zero where
        index_L is zero).
    LhWhLhT_hat, LvWvLvT_hat, LtWtLtT_hat : np.ndarray, (p, p)
        Posterior mean of L W L^T, the prior precision of the bias-correction coefficients.
    history : dict or None
        Per-iteration x_hat and omega_hat, filled by fit() when generate_history=True.
        Read it with getHistory().
    """

    def __init__(self, model_inner: BayesianModelUserInterface,
                 iter_count: int = 100, reduced_iter_count_IM: int | None = 10, correct_positivity_sigma: bool = False,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 range_interval_constant: float = 1.1,
                 theta_0: float = 1e-10, rho_0: float = 1e-10,
                 l_0: float = 0, index_L: np.ndarray | None = None,
                 kappa_h_0: float = 1e-10, nu_h_0: float = 1e-10, zeta_h_0: float = 1e-2, eta_h_0: float = 1e-2,
                 kappa_v_0: float = 1e-10, nu_v_0: float = 1e-10, zeta_v_0: float = 1e-2, eta_v_0: float = 1e-2,
                 kappa_t_0: float = 1e-10, nu_t_0: float = 1e-10, zeta_t_0: float = 1e-2, eta_t_0: float = 1e-2,
                 show_progress: bool = True,
                 reduced_warmup_IM: int | None = None,
                 covariance_clip_mode: Literal["warn", "silent", "off"] = "warn") -> None:
        """
        Initialization of the model.
        Mainly prior params are saved and modifications to fit.

        Parameters
        ----------
        model_inner : BayesianModelUserInterface
            model used in fit method.
            For Gibbs inner model, please do not forget to change defaults appropriately
            (reduced_iter_count_IM must stay larger than reduced_warmup_IM).
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 100.
        reduced_iter_count_IM : int or None, optional
            None = does no reduction.
            int = sets value of iter_count in model_inner to the value passed (after first iteration).
            The default is 10.
        correct_positivity_sigma : bool, optional
            Whether or not to correct positivity.
            The default is False.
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
        range_interval_constant : float, optional
            Constant that creates a range [-value, +value] bounding Lx x from [h,v,t].
            The default is 1.1.
        theta_0 : float, optional
            Prior value for theta (used for omega).
            The default is 1e-10.
        rho_0 : float, optional
            Prior value for rho (used for omega).
            The default is 1e-10.
        l_0 : float, optional
            Prior value for elements of L (used for L).
            The default is 0.
        index_L : np.ndarray, (p,p) or None, optional
            Index lower diagonal matrix enforcing covariance interactions.
            Values should be 1 for active elements, 0 non-active.
            Diagonal is always 0, only elements below diagonal can be active.
            None = generate index_L to match Sparse model (generates warning).
            np.ndarray = use given structure.
        kappa_x_0 : float, optional
            x is [h,v,t]
            Prior value for nu_x (used for W).
            The default is 1e-10.
        nu_x_0 : float, optional
            x is [h,v,t]
            Prior value for nu_x (used for W).
            The default is 1e-10.
        zeta_x_0 : float, optional
            x is [h,v,t]
            Prior value for zeta_x_j (used for L).
            The default is 1e-2.
        eta_x_0 : float, optional
            x is [h,v,t]
            Prior value for eta_x_j (used for L).
            The default is 1e-2.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is True.
        reduced_warmup_IM : int or None, optional
            None = does no reduction (compatible with models without warmup).
            int = sets value of warmup in model_inner to the value passed (after first iteration).
            Set this parameter to non-None value only for Gibbs inner model.
            The default is None.
        covariance_clip_mode : {"warn", "silent", "off"}, optional
            How to handle sigma_H's (and the per-column L_sigma_j_hat's) diagonal coming
            back negative from an ill-conditioned inversion in _update_h/_update_LPsi
            (mathematically impossible, but possible in floating point). "warn" floors it to
            a tiny positive value and raises a RuntimeWarning; "silent" floors it the same
            way without warning; "off" leaves the matrices untouched (restores the pre-clip
            behaviour). Independent of model_inner's own covariance_clip_mode.
            The default is "warn".
        """

        # Init the basic structure of a model
        super().__init__(model_inner, iter_count=iter_count, reduced_iter_count_IM=reduced_iter_count_IM,
                     generate_history = generate_history,
                     flag_check_convergence=flag_check_convergence, convergence_limit_iter=convergence_limit_iter,
                     correct_positivity_sigma = correct_positivity_sigma,
                     show_progress=show_progress, reduced_warmup_IM = reduced_warmup_IM )

        if covariance_clip_mode not in ("warn", "silent", "off"):
            raise ValueError(
                f"Unknown covariance_clip_mode '{covariance_clip_mode}'; expected one of "
                "'warn', 'silent', 'off'."
            )
        self._covariance_clip_mode = covariance_clip_mode

        # Prior values
        self.theta_0 = theta_0
        self.rho_0 = rho_0

        self.kappa_h_0 = kappa_h_0
        self.nu_h_0 = nu_h_0
        self.zeta_h_0 = zeta_h_0
        self.eta_h_0 = eta_h_0

        self.kappa_v_0 = kappa_v_0
        self.nu_v_0 = nu_v_0
        self.zeta_v_0 = zeta_v_0
        self.eta_v_0 = eta_v_0

        self.kappa_t_0 = kappa_t_0
        self.nu_t_0 = nu_t_0
        self.zeta_t_0 = zeta_t_0
        self.eta_t_0 = eta_t_0

        self.l_0 = l_0
        self.index_L = index_L
        self.range_interval_constant = range_interval_constant

        # Topology used in fit (index_L, or the default) and its active-row structure
        # (set in _init_update, requires the number of measurements p)
        self._index_L_in = None
        self._index_L_with_diag = None
        self.active_rows_indexes_with_diag = None
        self.active_rows_indexes = None
        self.active_rows_indexes_relative = None

        # Estimates per correction axis h, v, t (set in _init_update and the H updates)
        self.sigma_h_hat, self.sigma_v_hat, self.sigma_t_hat = None, None, None
        self.hhhh_hat, self.hvhv_hat, self.htht_hat = None, None, None
        self.Lh_hat, self.Lv_hat, self.Lt_hat = None, None, None
        self.arr_sigma_Lh_j_hat, self.arr_sigma_Lv_j_hat, self.arr_sigma_Lt_j_hat = None, None, None
        self.LhWhLhT_hat, self.LvWvLvT_hat, self.LtWtLtT_hat = None, None, None
        self.psih_hat, self.psiv_hat, self.psit_hat = None, None, None


    def _generate_default_L(self) -> np.ndarray:
        """
        Generates default index_L as zero-diagonal identity (Sparse-equivalent).
        Issues a warning as the model runs without spatial topology.

        Returns
        -------
        np.ndarray, (p,p)
            Default index_L (all zeros). self.index_L itself is left as None.
        """

        warnings.warn("index_L was not passed (is None), model runs without topology and is using default Sparse model for all bias-corr coeficients H")
        return np.zeros((self.p,self.p)) # or: 0*np.eye(self.p)


    def _is_L_valid(self) -> bool:
        """
        Validates shape and structure constraints of index_L.

        Returns
        -------
        bool
            True if index_L is 2D, square, matches M row dimension, has zero diagonal
            and has no active elements above the diagonal (strictly lower-triangular).
        """

        no_extra_shape = len(self.index_L.shape) == 2
        if not no_extra_shape:
            return False

        is_index_L_square = self.index_L.shape[0] == self.index_L.shape[1]
        do_dimensions_match = self.index_L.shape[0] == self.M.shape[0]
        if not (is_index_L_square and do_dimensions_match):
            return False

        # Check no value on diag
        for val in np.diag(self.index_L):
            if val != 0:
                return False

        # Check no value above diag (only elements below diagonal can be active)
        if np.any(np.triu(self.index_L, k=1) != 0):
            return False

        return True


    def _init_update(self, y: np.ndarray, M: np.ndarray, Mh: np.ndarray, Mv: np.ndarray, Mt: np.ndarray) -> None:
        """
        Init before update. Sets up variables before optimisation starts.
        Split from init as this requires y and all M matrices.

        For ElasticBilinearModel:
            initializes M_tilde to M, bias correction coefficient vectors (Hh, Hv, Ht) to zero,
            lower triangular L matrices (Lh, Lv, Lt) with prior l_0 on off-diagonal,
            per-column covariance arrays of L, and precomputes active index structures.
            self.index_L (the user input) is never modified, so fit() can be called repeatedly.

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

        # Init L
        if self.index_L is None:
            _index_L_in = self._generate_default_L()
        else:
            if not self._is_L_valid():
                raise ValueError("index_L must be a p x p strictly lower-triangular matrix (zeros on and above the diagonal) [M is of shape p x n]")
            _index_L_in = self.index_L

        # Init rest
        self.HhMh_hat = np.zeros_like(Mh)
        self.HvMv_hat = np.zeros_like(Mv)
        self.HtMt_hat = np.zeros_like(Mt)

        self.bias_corr = (np.zeros(self.p),
                          np.zeros(self.p),
                          np.zeros(self.p))

        self.Lh_hat = np.eye(self.p) + _index_L_in.copy() * self.l_0
        self.Lv_hat = np.eye(self.p) + _index_L_in.copy() * self.l_0
        self.Lt_hat = np.eye(self.p) + _index_L_in.copy() * self.l_0

        self._index_L_in = _index_L_in.copy()
        self._index_L_with_diag = _index_L_in + np.eye(self.p)

        # Precompute active rows for each col of index_L
        # Used for correct calculation of Wh, LhWhLhT, etc.
        self.active_rows_indexes_with_diag, self.active_rows_indexes, self.active_rows_indexes_relative = model_utils.precomputeActiveIndexes(self._index_L_with_diag)

        self.LhWhLhT_hat = self.Lh_hat @ self.Lh_hat.T
        self.LvWvLvT_hat = self.Lv_hat @ self.Lv_hat.T
        self.LtWtLtT_hat = self.Lt_hat @ self.Lt_hat.T

        # arr_sigma_Lh_j[col] stores sigma of Lh[col:,col]
        self.arr_sigma_Lh_j_hat = [np.zeros((len(self.active_rows_indexes_with_diag[col]), len(self.active_rows_indexes_with_diag[col])))
                                 for col in range(self.p - 1)]
        self.arr_sigma_Lv_j_hat = [np.zeros((len(self.active_rows_indexes_with_diag[col]), len(self.active_rows_indexes_with_diag[col])))
                                 for col in range(self.p - 1)]
        self.arr_sigma_Lt_j_hat = [np.zeros((len(self.active_rows_indexes_with_diag[col]), len(self.active_rows_indexes_with_diag[col])))
                                 for col in range(self.p - 1)]

        self.psih_hat = 1.0 * self._index_L_in.copy()
        self.psiv_hat = 1.0 * self._index_L_in.copy()
        self.psit_hat = 1.0 * self._index_L_in.copy()


    def _update_Hh(self) -> None:
        """
        Runs generic H update for horizontal direction and stores HhMh_hat.
        """

        self.hh_hat, self.sigma_h_hat, self.hhhh_hat,\
        self.Lh_hat, self.arr_sigma_Lh_j_hat, self.LhWhLhT_hat, self.psih_hat = self._update_H_generic(self.Mh,
                                                                                               self.HvMv_hat, self.HtMt_hat, self.Lh_hat,
                                                                                               self.arr_sigma_Lh_j_hat, self.LhWhLhT_hat, self.psih_hat,
                                                                                                   self.kappa_h_0, self.nu_h_0, self.zeta_h_0, self.eta_h_0)
        self.HhMh_hat = self.hh_hat.reshape(-1, 1) * self.Mh


    def _update_Hv(self) -> None:
        """
        Runs generic H update for vertical direction and stores HvMv_hat.
        """

        self.hv_hat, self.sigma_v_hat, self.hvhv_hat,\
        self.Lv_hat, self.arr_sigma_Lv_j_hat, self.LvWvLvT_hat, self.psiv_hat = self._update_H_generic(self.Mv,
                                                                                               self.HhMh_hat, self.HtMt_hat, self.Lv_hat,
                                                                                               self.arr_sigma_Lv_j_hat, self.LvWvLvT_hat, self.psiv_hat,
                                                                                                   self.kappa_v_0, self.nu_v_0, self.zeta_v_0, self.eta_v_0)
        self.HvMv_hat = self.hv_hat.reshape(-1, 1) * self.Mv


    def _update_Ht(self) -> None:
        """
        Runs generic H update for temporal dimension and stores HtMt_hat.
        """

        self.ht_hat, self.sigma_t_hat, self.htht_hat,\
        self.Lt_hat, self.arr_sigma_Lt_j_hat, self.LtWtLtT_hat, self.psit_hat = self._update_H_generic(self.Mt,
                                                                                               self.HhMh_hat, self.HvMv_hat, self.Lt_hat,
                                                                                               self.arr_sigma_Lt_j_hat, self.LtWtLtT_hat, self.psit_hat,
                                                                                                   self.kappa_t_0, self.nu_t_0, self.zeta_t_0, self.eta_t_0)
        self.HtMt_hat = self.ht_hat.reshape(-1, 1) * self.Mt


    def _fit_bias_corr(self) -> None:
        """
        One outer-iteration update of the spatiotemporal bias correction.

        Updates omega_hat, then the three bias-correction directions (Hh, Hv,
        Ht) via _update_Hh/_update_Hv/_update_Ht.
        """

        # update omega
        self._update_omega()
        order = [0,1,2]

        for val in order:
            if val == 0:
                # update Hh
                self._update_Hh()
            if val == 1:
                # update Hv
                self._update_Hv()
            if val == 2:
                # update Ht
                self._update_Ht()

        # update Mtilde
        self._update_Mtilde()

        # save used bias corrections and prep new ones
        self.bias_corr = (self.hh_hat.reshape(-1),
                             self.hv_hat.reshape(-1),
                             self.ht_hat.reshape(-1))


    def _update_Mtilde(self) -> None:
        # First moment
        self.M_tilde = self.M + self.HhMh_hat + self.HvMv_hat + self.HtMt_hat

        # Second moment
        self.MTM_tilde  = self.M.T @ (self.M + self.HhMh_hat + self.HvMv_hat + self.HtMt_hat)
        self.MTM_tilde += self.HhMh_hat.T @ (self.M + self.HvMv_hat + self.HtMt_hat)
        self.MTM_tilde += self.HvMv_hat.T @ (self.M + self.HhMh_hat + self.HtMt_hat)
        self.MTM_tilde += self.HtMt_hat.T @ (self.M + self.HhMh_hat + self.HvMv_hat)
        hat_hh2 = np.diag(self.hhhh_hat)
        hat_hv2 = np.diag(self.hvhv_hat)
        hat_ht2 = np.diag(self.htht_hat)
        self.MTM_tilde += (self.Mh.T * hat_hh2[np.newaxis, :]) @ self.Mh \
                        + (self.Mv.T * hat_hv2[np.newaxis, :]) @ self.Mv \
                        + (self.Mt.T * hat_ht2[np.newaxis, :]) @ self.Mt


    def _update_omega(self) -> None:
        theta = self.theta_0 + self.p / 2
        rho = self.rho_0 + 0.5 * (
            (self.y.T @ self.y).squeeze()
            - 2 * (self.y.T @ self.M_tilde @ self.x_hat).squeeze()
            + np.trace(self.xxT_hat @ self.MTM_tilde)
        )
        self.omega_hat = (theta / rho).squeeze()


    def _update_h(self, M_matching: np.ndarray, HM1: np.ndarray, HM2: np.ndarray,
                 LWLT_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # calculate multivariate normal moments
        MxxT = M_matching @ self.xxT_hat

        # # Original, unoptimised
        # sigma_H = np.linalg.inv(self.omega_hat * np.diag(np.diagonal(MxxT @ M_matching.T)) + LWLT_hat)
        # sigma_H = model_utils.clipCovarianceDiag(sigma_H, self._covariance_clip_mode)
        #
        # mu_H = self.omega_hat * sigma_H @ (\
        #     np.diag(M_matching @ self.x_hat @ self.y.T)\
        #     - np.diag(MxxT @ self.M.T)\
        #     - np.diag(HM1 @ MxxT.T)\
        #     - np.diag(HM2 @ MxxT.T)\
        #     )

        # Optimised to use sum instead of matmul
        diag_MxxT_Mmatching = np.sum(MxxT * M_matching, axis=1)
        sigma_H = np.linalg.inv(self.omega_hat * np.diag(diag_MxxT_Mmatching) + LWLT_hat)
        sigma_H = model_utils.clipCovarianceDiag(sigma_H, self._covariance_clip_mode)

        mu_H = self.omega_hat * sigma_H @ (\
            (M_matching @ self.x_hat).reshape(-1) * self.y.reshape(-1)\
            - np.sum(MxxT * self.M, axis=1)\
            - np.sum(HM1 * MxxT, axis=1)\
            - np.sum(HM2 * MxxT, axis=1)\
            )

        # take tN(mu, sigma, -range, +range)
        h_mu_hat, h_mu_SM_prep_hat = model_utils.translateMomentsNormalToTruncatedNormalVector(mu_H.reshape(-1), np.diag(sigma_H),
                                                                             -self.range_interval_constant, self.range_interval_constant)
        # make dimension match
        h_mu_hat = h_mu_hat.reshape(-1,1)
        h_var_hat = h_mu_SM_prep_hat.reshape(-1,1) - h_mu_hat**2
        h_SM_hat = h_mu_hat @ h_mu_hat.T + np.diag(h_var_hat.reshape(-1))

        # Correct for sigma
        if self._correct_positivity_sigma:
            h_SM_hat = model_utils.positivitySigmaCorrection(h_mu_hat, np.diag(h_var_hat.reshape(-1)), sigma_H)

        return h_mu_hat, h_var_hat, h_SM_hat


    def _update_W(self, kappa_0: float, nu_0: float, h_SM_hat: np.ndarray, L_hat: np.ndarray,
                 arr_sigma_L_j_hat: list[np.ndarray]) -> np.ndarray:
        kappa = kappa_0 + 0.5 * np.ones(self.p)
        nu = np.ones(self.p)

        for j in range(self.p - 1):
            # # Unoptimized more readable version
            # nu_j = L_hat[j:, j] @ h_SM_hat[j:, j:] @ L_hat[j:, j]

            # off_rows  = self.active_rows_indexes[j]
            # if len(off_rows) > 0:
                # local_off = off_rows - j # local in [0, p-j)
                # nu_j += np.sum(arr_sigma_L_j_hat[j][1:,1:] * h_SM_hat[j:, j:][np.ix_(local_off, local_off)])
            # nu[j] = nu_j

            # Optimized used version
            rows = self.active_rows_indexes_with_diag[j]
            L_j_active  = L_hat[rows, j]
            h_SM_active  = h_SM_hat[np.ix_(rows, rows)]
            nu_j = L_j_active @ h_SM_active @ L_j_active

            off_rows = self.active_rows_indexes[j]
            if len(off_rows) > 0:
                nu_j += np.sum(arr_sigma_L_j_hat[j][1:, 1:] * h_SM_active[1:, 1:])

            nu[j] = nu_j

        # Last element: no sigma uncertainty
        j = self.p - 1
        nu[j] = L_hat[j, j] ** 2 * h_SM_hat[j, j]

        nu = nu_0 + 0.5 * nu
        W_hat = np.diag(kappa / nu)
        return W_hat


    def _update_LPsi(self, zeta_0: float, eta_0: float, h_SM_hat: np.ndarray, W_hat: np.ndarray,
                    L_hat: np.ndarray, arr_sigma_L_j: list[np.ndarray],
                    psi_hat: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
        for col in range(self.p - 1):
            rows = self.active_rows_indexes_with_diag[col]
            off_rows = self.active_rows_indexes[col]
            k = len(rows)

            # skip cols without active index in index_L
            if k == 1:
                continue

            # prep tmp values
            h_SM_active = h_SM_hat[np.ix_(rows, rows)][1:, 1:]
            psi_diag = np.diag(psi_hat[rows[1:], col])

            # update L
            # update sigma_L
            L_sigma_j_hat = np.zeros((k, k))
            L_sigma_sub = np.linalg.inv(psi_diag + h_SM_active * W_hat[col, col])
            L_sigma_j_hat[1:, 1:] = model_utils.clipCovarianceDiag(L_sigma_sub, self._covariance_clip_mode)
            # save to arr_sigma_L_j
            arr_sigma_L_j[col] = L_sigma_j_hat

            # update L_hat
            posPartMu_active = self.l_0 * psi_hat[off_rows, col]
            negPartMu_active = W_hat[col, col] * h_SM_hat[off_rows, col] * self._index_L_with_diag[off_rows, col]
            L_hat[off_rows, col] = (L_sigma_j_hat[1:, 1:] @ ((posPartMu_active - negPartMu_active).reshape(-1, 1))).reshape(-1)

            # update psi_hat
            # calculate second moment of L_j efficiently
            diag_LLT = L_hat[col:, col] ** 2
            diag_LLT[off_rows - col] += np.diag(L_sigma_j_hat[1:, 1:])

            zetaj = zeta_0 + 0.5 * np.ones(self.p - col)
            etaj  = eta_0  + 0.5 * (
                diag_LLT
                - 2.0 * self.l_0 * L_hat[col:, col]
                + self.l_0 ** 2
            )

            # save values
            psi_hat[off_rows, col] = (
                zetaj[off_rows - col] / etaj[off_rows - col]
            ) * self._index_L_with_diag[off_rows, col]

        # Calculate temporary matrix tmp_LWLT_hat
        tmp_LWLT_hat = np.zeros((self.p, self.p))
        for j in range(self.p - 1):
            rows = self.active_rows_indexes_with_diag[j]
            if len(rows) < 2:
                continue
            tmp_LWLT_hat[np.ix_(rows, rows)] += W_hat[j, j] * arr_sigma_L_j[j]

        LWLT_hat = L_hat @ W_hat @ L_hat.T + tmp_LWLT_hat

        return L_hat, arr_sigma_L_j, LWLT_hat, psi_hat


    def _update_H_generic(self, M_matching: np.ndarray, HM1: np.ndarray, HM2: np.ndarray,
                         L_matching: np.ndarray, arr_sigma_L_matching_j: list[np.ndarray],
                         LWLT_matching: np.ndarray, psi_matching_hat: np.ndarray,
                         kappa_matching_0: float, nu_matching_0: float, zeta_matching_0: float,
                         eta_matching_0: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                                                          list[np.ndarray], np.ndarray, np.ndarray]:
        # update h
        h_mu_hat, h_var_hat, h_SM_hat = self._update_h(M_matching, HM1, HM2, LWLT_matching)

        # update W
        W_hat = self._update_W(kappa_matching_0, nu_matching_0,
                             h_SM_hat, L_matching, arr_sigma_L_matching_j)

        # update L+psi
        L_hat, arr_sigma_L_j, LWLT_hat, psi_hat = self._update_LPsi(zeta_matching_0, eta_matching_0,
                                                                h_SM_hat, W_hat, L_matching, arr_sigma_L_matching_j, psi_matching_hat)

        return h_mu_hat, h_var_hat, h_SM_hat, L_hat, arr_sigma_L_j, LWLT_hat, psi_hat
