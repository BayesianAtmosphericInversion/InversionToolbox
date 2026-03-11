import numpy as np
import models.modelUtils as modelUtils
from models.bias_corr.GeneralBilinearModel import BilinearModelUserInterface

import warnings

# TODO otestovat Gibbse (po updatu)

class ElasticBilinearModel(BilinearModelUserInterface):
    """
    Implementation of a bilinear model utilizing bias correction
    Presented in (DOI): https://doi.org/10.1016/j.jhazmat.2021.127776
    
    Uses 3 correctional matricies (h,v,t) and general lower diagonal L matricies to correct for them.
    """
    
    def __init__(self, model_inner,
                 iter_count=100, reduced_iter_count_IM = 10, correct_positivity_sigma = False,
                 generate_history = False, range_interval_constant = 1.1,
                 theta_0 = 1e-10, rho_0 = 1e-10,
                 l_0 = 0, indexL = None,
                 kappa_h_0 = 1e-10, nu_h_0 = 1e-10, zeta_h_0 = 1e-2, eta_h_0 = 1e-2,
                 kappa_v_0 = 1e-10, nu_v_0 = 1e-10, zeta_v_0 = 1e-2, eta_v_0 = 1e-2,
                 kappa_t_0 = 1e-10, nu_t_0 = 1e-10, zeta_t_0 = 1e-2, eta_t_0 = 1e-2,
                 print_progress = 0):
        """
        Initialization of the model.
        Mainly prior params are saved and modifications to fit.

        Parameters
        ----------
        model_inner : child of BayesianModelUseInterface
            model used in fit method.
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 100.
        reduced_iter_count_IM : None/int, optional
            None = does no reduction.
            int = sets value of iter_count in model_inner to the value passed (after first iteration).
            The default is 10.
        correct_positivity_sigma : bool, optional
            Whether or not to correct positivity.
            The default is True.
        generate_history : bool, optional
            Whether or not to track history.
            The default is False.
        range_interval_constant : double, optional
            Constant that creates a range [-value, +value] bounding Lx x from [h,v,t].
            The default is 1.1.
        theta_0 : double, optional
            Prior value for theta (used for omega).
            The default is 1e-10.
        rho_0 : double, optional
            Prior value for rho (used for omega).
            The default is 1e-10.
        l_0 : double, optional
            Prior value for elements of L (used for L).
            The default is 1e-10.
        indexL : None/np.array (p,p), optional
            Index lower diagonal matrix enforcing covariance interactions.
            Values should be 1 for active elements, 0 non-active.
            Diagonal is always 0, only elements below diagonal can be active.
            None = generate indexL to match Sparse model (generates warning).
            np.array = use given structure.
        kappa_x_0 : double, optional
            x is [h,v,t]
            Prior value for nu_x (used for W).
            The default is 1e-10.
        nu_x_0 : double, optional
            x is [h,v,t]
            Prior value for nu_x (used for W).
            The default is 1e-10.
        zeta_x_0 : double, optional
            x is [h,v,t]
            Prior value for zeta_x_j (used for L).
            The default is 1e-2.
        eta_x_0 : double, optional
            x is [h,v,t]
            Prior value for eta_x_j (used for L).
            The default is 1e-2.
        print_progress : int, optional
            Whether or not to print each print_progress-iterations.
            The default is 0.
        """
        
        # Init the basic structure of a model
        super().__init__(model_inner, iter_count=iter_count, reduced_iter_count_IM=reduced_iter_count_IM,
                     generate_history = generate_history,
                     correct_positivity_sigma = correct_positivity_sigma,
                     print_progress=print_progress)
        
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
        self.indexL = indexL
        self.range_interval_constant = range_interval_constant


    def generate_default_L(self):
        # Default L is Sparse (LVLT reduces to V), but gives warning
        warnings.warn("indexL was not passed (is None), model runs without topology and is using default Sparse model for all bias-corr coeficients H")
        self.indexL = 0*np.eye(self.p)


    def isLValid(self):
        no_extra_shape = len(self.indexL.shape) == 2
        is_indexL_square = self.indexL.shape[0] == self.indexL.shape[1]
        do_dimensions_match = self.indexL.shape[0] == self.M.shape[0]
        
        # Check no value on diag
        for val in np.diag(self.indexL):
            if val != 0:
                return False
        
        return no_extra_shape and is_indexL_square and do_dimensions_match


    def init_update(self, y, M, Mh, Mv, Mt):
        # Init basic update
        super().init_update(y, M, Mh, Mv, Mt)
        
        # Save Ms
        self.M, self.Mh, self.Mv, self.Mt = M, Mh, Mv, Mt
        self.p = self.M.shape[0]
        self.m = self.M.shape[1]
        
        # Init M_tilde
        self.M_tilde = self.M.copy()
        self.MTM_tilde = self.M_tilde.T @ self.M_tilde
        
        # Save y
        self.y = y.reshape(-1,1)
        
        # Init L
        if self.indexL is None:
            self.generate_default_L()
        else:
            if not self.isLValid():
                raise ValueError("Size of indexL mis-match detected. L needs to be matrix of shape m x m [M is of shape m x n]")
        
        # Init rest
        self.HhMh_hat = np.zeros_like(Mh)
        self.HvMv_hat = np.zeros_like(Mv)
        self.HtMt_hat = np.zeros_like(Mt)
        
        self.bias_corr = (np.zeros((self.p, self.p)),
                          np.zeros((self.p, self.p)),
                          np.zeros((self.p, self.p)))
        
        self.Lh_hat = np.eye(self.p) + self.indexL.copy() * self.l_0
        self.Lv_hat = np.eye(self.p) + self.indexL.copy() * self.l_0
        self.Lt_hat = np.eye(self.p) + self.indexL.copy() * self.l_0
        
        self.indexLIn = self.indexL.copy()
        self.indexL   = self.indexL + np.eye(self.p)
        
        # Precompute active rows for each col of indexL
        # Used for correct calculation of Wh, LhWhLhT, etc.
        self.active_rows_indexes_with_diag, self.active_rows_indexes, self.active_rows_indexes_relative = modelUtils.precompute_active_indexes(self.indexL)
        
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
        
        self.psih_hat = 1.0 * self.indexLIn.copy()
        self.psiv_hat = 1.0 * self.indexLIn.copy()
        self.psit_hat = 1.0 * self.indexLIn.copy()


    def _fitBiasCorr(self):
        # update omega
        self.update_omega()
        
        # update Hh
        self.hh_hat, self.sigma_h_hat, self.hhhh_hat,\
        self.Lh_hat, self.arr_sigma_Lh_j_hat, self.LhWhLhT_hat, self.psih_hat = self.update_H_generic(self.Mh,
                                                                                               self.HvMv_hat, self.HtMt_hat, self.Lh_hat,
                                                                                               self.arr_sigma_Lh_j_hat, self.LhWhLhT_hat, self.psih_hat,
                                                                                                   self.kappa_h_0, self.nu_h_0, self.zeta_h_0, self.eta_h_0)
        self.HhMh_hat = self.hh_hat.reshape(-1, 1) * self.Mh
        
        # update Hv
        self.hv_hat, self.sigma_v_hat, self.hvhv_hat,\
        self.Lv_hat, self.arr_sigma_Lv_j_hat, self.LvWvLvT_hat, self.psiv_hat = self.update_H_generic(self.Mv,
                                                                                               self.HhMh_hat, self.HtMt_hat, self.Lv_hat,
                                                                                               self.arr_sigma_Lv_j_hat, self.LvWvLvT_hat, self.psiv_hat,
                                                                                                   self.kappa_v_0, self.nu_v_0, self.zeta_v_0, self.eta_v_0)
        self.HvMv_hat = self.hv_hat.reshape(-1, 1) * self.Mv
        
        # update Ht
        self.ht_hat, self.sigma_t_hat, self.htht_hat,\
        self.Lt_hat, self.arr_sigma_Lt_j_hat, self.LtWtLtT_hat, self.psit_hat = self.update_H_generic(self.Mt,
                                                                                               self.HhMh_hat, self.HvMv_hat, self.Lt_hat,
                                                                                               self.arr_sigma_Lt_j_hat, self.LtWtLtT_hat, self.psit_hat,
                                                                                                   self.kappa_t_0, self.nu_t_0, self.zeta_t_0, self.eta_t_0)
        self.HtMt_hat = self.ht_hat.reshape(-1, 1) * self.Mt
        
        # update Mtilde
        self.update_Mtilde()
        
        # save used bias corrections and prep new ones
        self.bias_corr = (np.diag(self.hh_hat.reshape(-1)),
                             np.diag(self.hv_hat.reshape(-1)),
                             np.diag(self.ht_hat.reshape(-1)))


    def update_Mtilde(self):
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


    def update_omega(self):
        theta = self.theta_0 + self.p / 2
        rho = self.rho_0 + 0.5 * (
            (self.y.T @ self.y).squeeze()
            - 2 * (self.y.T @ self.M_tilde @ self.x_hat).squeeze()
            + np.trace(self.xxT_hat @ self.MTM_tilde)
        )
        self.omega_hat = (theta / rho).squeeze()


    def update_h(self, M_matching, HM1, HM2, LWLTHat):
        # calculate multivariate normal moments
        MxxT = M_matching @ self.xxT_hat
        sigma_H = np.linalg.inv(self.omega_hat * np.diag(np.diagonal(MxxT @ M_matching.T)) + LWLTHat)
        
        mu_H = self.omega_hat * sigma_H @ (\
            np.diag(M_matching @ self.x_hat @ self.y.T)\
            - np.diag(MxxT @ self.M.T)\
            - np.diag(HM1 @ MxxT.T)\
            - np.diag(HM2 @ MxxT.T)\
            )
        
        # take tN(mu, sigma, -range, +range)
        hmuHat, hmuSMPrepHat = modelUtils.translateMomentsNormalToTruncatedNormalVector(mu_H.reshape(-1), np.diag(sigma_H),
                                                                             -self.range_interval_constant, self.range_interval_constant)
        # make dimension match
        hmuHat = hmuHat.reshape(-1,1)
        hvarHat = hmuSMPrepHat.reshape(-1,1) - hmuHat**2
        hSMHat = hmuHat @ hmuHat.T + np.diag(hvarHat.reshape(-1))
        
        # Correct for sigma
        if self._correct_positivity_sigma:
            hSMHat = modelUtils.positivity_sigma_correction(hmuHat, hvarHat, sigma_H)
        
        return hmuHat, hvarHat, hSMHat


    def update_W(self, kappa0, nu0, hSMHat, L_hat, arr_sigma_L_j_hat):
        kappa = kappa0 + 0.5 * np.ones(self.p)
        nu = np.ones(self.p)
        
        for j in range(self.p - 1):
            # # Unoptimized more readable version
            # nu_j = L_hat[j:, j] @ hSMHat[j:, j:] @ L_hat[j:, j]
            
            # off_rows  = self.active_rows_indexes[j]
            # if len(off_rows) > 0:
                # local_off = off_rows - j # local in [0, p-j)
                # nu_j += np.sum(arr_sigma_L_j_hat[j][1:,1:] * hSMHat[j:, j:][np.ix_(local_off, local_off)])
            
            # nu[j] = nu_j
            
            # Optimized used version
            rows = self.active_rows_indexes_with_diag[j]
            L_j_active  = L_hat[rows, j]
            hSM_active  = hSMHat[np.ix_(rows, rows)]
            nu_j = L_j_active @ hSM_active @ L_j_active

            off_rows = self.active_rows_indexes[j]
            if len(off_rows) > 0:
                nu_j += np.sum(arr_sigma_L_j_hat[j][1:, 1:] * hSM_active[1:, 1:])
            
            nu[j] = nu_j
        
        # Last element: no sigma uncertainty
        j = self.p - 1
        nu[j] = L_hat[j, j] ** 2 * hSMHat[j, j]
        
        nu = nu0 + 0.5 * nu
        WHat = np.diag(kappa / nu)
        return WHat


    def update_LPsi(self, zeta0, eta0, hSMHat, WHat, L_hat, arr_sigma_L_j, psi_hat):
        for col in range(self.p - 1):
            rows = self.active_rows_indexes_with_diag[col]
            off_rows = self.active_rows_indexes[col]
            k = len(rows)
            
            # skip cols without active index in indexL
            if k == 1:
                continue
            
            # prep tmp values
            hSM_active = hSMHat[np.ix_(rows, rows)][1:, 1:]
            psi_diag = np.diag(psi_hat[rows[1:], col])
            
            # update L
            # update sigma_L
            L_sigma_j_hat = np.zeros((k, k))
            L_sigma_j_hat[1:, 1:] = np.linalg.inv(psi_diag + hSM_active * WHat[col, col])
            # save to arr_sigma_L_j
            arr_sigma_L_j[col] = L_sigma_j_hat

            # update L_hat
            posPartMu_active = self.l_0 * psi_hat[off_rows, col]
            negPartMu_active = WHat[col, col] * hSMHat[off_rows, col] * self.indexL[off_rows, col]
            L_hat[off_rows, col] = (L_sigma_j_hat[1:, 1:] @ ((posPartMu_active - negPartMu_active).reshape(-1, 1))).reshape(-1)

            # update psi_hat
            # calculate second moment of L_j efficiently
            diag_LLT = L_hat[col:, col] ** 2
            diag_LLT[off_rows - col] += np.diag(L_sigma_j_hat[1:, 1:])
            
            zetaj = zeta0 + 0.5 * np.ones(self.p - col)
            etaj  = eta0  + 0.5 * (
                diag_LLT
                - 2.0 * self.l_0 * L_hat[col:, col]
                + self.l_0 ** 2
            )
            
            # save values
            psi_hat[off_rows, col] = (
                zetaj[off_rows - col] / etaj[off_rows - col]
            ) * self.indexL[off_rows, col]
        
        # Calculate temporary matrix tmpLWLTHat
        tmpLWLTHat = np.zeros((self.p, self.p))
        for j in range(self.p - 1):
            rows = self.active_rows_indexes_with_diag[j]
            if len(rows) < 2:
                continue
            tmpLWLTHat[np.ix_(rows, rows)] += WHat[j, j] * arr_sigma_L_j[j]
        
        LWLTHat = L_hat @ WHat @ L_hat.T + tmpLWLTHat
        
        return L_hat, arr_sigma_L_j, LWLTHat, psi_hat


    def update_H_generic(self, M_matching, HM1, HM2,
                         L_matching, arr_sigma_L_matching_j, LWLT_matching, psi_matching_hat,
                         kappa_matching_0, nu_matching_0, zeta_matching_0, eta_matching_0):
        # update h
        hmuHat, hvarHat, hSMHat = self.update_h(M_matching, HM1, HM2, LWLT_matching)
        
        # update W
        WHat = self.update_W(kappa_matching_0, nu_matching_0,
                             hSMHat, L_matching, arr_sigma_L_matching_j)
        
        # update L+psi
        L_hat, arr_sigma_L_j, LWLTHat, psi_hat = self.update_LPsi(zeta_matching_0, eta_matching_0,
                                                                hSMHat, WHat, L_matching, arr_sigma_L_matching_j, psi_matching_hat)
        
        return hmuHat, hvarHat, hSMHat, L_hat, arr_sigma_L_j, LWLTHat, psi_hat


    def init_history(self):
        """
        Init tracking of history
        """
        
        # Default implementation tracks: x_hat + omega_hat
        self.history = {"x_hat": [], "omega_hat": []}


    def update_history(self):
        """
        Update history
        """
        
        # Default implementation tracks: x_hat + omega_hat
        self.history["x_hat"].append(self.x_hat.reshape(-1))
        self.history["omega_hat"].append(self.omega_hat)
