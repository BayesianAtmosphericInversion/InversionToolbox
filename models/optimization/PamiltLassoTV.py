import numpy as np

import models.modelUtils as modelUtils
from models.optimization.GeneralPamilt import GeneralPamilt


class PamiltLassoTV(GeneralPamilt):
    """
    Projected Alternating MInimization with L1-norm and Total variation
    regularization (PAMILT) -- the article's actual proposed method (combined
    L1+TV x-update).

    Reference: blind_pam_test_dxw_v6.m, 'lassotv' branch of the finallossfunc
    switch (lines 54-85). See GeneralPamilt for the shared kernel/init/fit/predict
    machinery and the full article reference.

    Minimizes the L1+TV-regularized joint correction model (article Eq. 4):
    min_{W,x} 1/2||W*M*x - y||_2^2 + lambda*(alpha*||x||_1 + (1-alpha)*||Dx||_1),
    s.t. W >= 0, center(diag(W)) = center_c.
    """

    def __init__(self, *args, alpha: float = 0.1, varying_ratio: bool = False, **kwargs) -> None:
        """
        Same parameters as GeneralPamilt.__init__, plus:

        Parameters
        ----------
        alpha : float, optional
            Weight of the L1-norm (sparsity) term relative to the TV (piecewise-
            constant) term, article Eq. 4. The article determines alpha=0.1
            empirically (Section 2.4) for all three validated experiments.
            The default is 0.1.
        varying_ratio : bool, optional
            Whether alpha decays (and 1-alpha correspondingly grows) by a factor of
            0.999 every 100 iterations, shifting the L1/TV balance over the course of
            the fit (blind_pam_test_dxw_v6.m 'varyingratio', lines 60-71). If the
            configured alpha is 0 (pure TV to start), the direction is reversed:
            (1-alpha) decays and alpha grows instead -- matching the MATLAB
            reference's asymmetric behaviour, whose decay check tests the ORIGINAL
            configured lassoratio rather than the currently-decayed value, so the
            direction is fixed for the whole run regardless of how far it has
            already decayed. The ETEX reference config leaves this off.
            The default is False.
        """

        super().__init__(*args, **kwargs)

        self.alpha = alpha
        self._varying_ratio = varying_ratio
        self._current_alpha = alpha


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Same as GeneralPamilt._init_update, plus resetting the L1/TV mix ratio
        (self._current_alpha) to self.alpha at the start of each fit() call, so a
        previous fit's decay (see varying_ratio) doesn't carry over.

        Parameters
        ----------
        y : np.array, (p,1)
            vector of measurements.
        M : np.array, (p,m)
            SRS matrix of system.
        """

        super()._init_update(y, M)
        self._current_alpha = self.alpha


    def _update_x(self) -> None:
        """
        Gradient step on x_hat (source estimate) combining L1 and TV penalties,
        followed by a positivity projection when self._positivity is set.

        Reference: blind_pam_test_dxw_v6.m lines 44-85 ('lassotv' branch), article
        Eq. 7 (corrigendum-corrected).
        """

        if self._varying_ratio and (self._fit_iter + 1) % 100 == 0:
            if self.alpha > 0:
                self._current_alpha *= 0.999
            else:
                self._current_alpha = 1 - (1 - self._current_alpha) * 0.999

        WA = self.k_hat.reshape(-1, 1) * self.M
        grad_data = WA.T @ (WA @ self.x_hat - self.y)
        grad_regu = (self._current_alpha * np.sign(self.x_hat)
                     + (1 - self._current_alpha) * modelUtils.gradAdj(np.sign(modelUtils.gradFwd(self.x_hat))))
        grad_x = grad_data + self.lambda_tv * grad_regu

        if self._adaptive_step:
            step = self._step_scale_x / max(1e-31, np.max(np.abs(grad_x)))
        else:
            step = self._step_scale_x
        self.x_hat = self.x_hat - step * grad_x

        if self._positivity:
            self.x_hat = self.x_hat * (self.x_hat > 0)
