import numpy as np

import models.modelUtils as modelUtils
from models.optimization.GeneralPamilt import GeneralPamilt


class PamiltAnisoTV(GeneralPamilt):
    """
    PAMILT variant using a pure (anisotropic) total-variation x-update, dropping
    the L1-norm term.

    Reference: blind_pam_test_dxw_v6.m, 'anisotv' branch of the finallossfunc
    switch (lines 93-99). Overrides only _update_x; kernel handling, init, fit,
    predict and history are all inherited unchanged from GeneralPamilt. Unlike
    PamiltLassoTV, this variant has no L1/TV mix to configure (lambda_tv weights
    the full, single TV term directly).
    """

    def _update_x(self) -> None:
        """
        Gradient step on x_hat using a pure TV penalty (no L1-norm term), followed
        by a positivity projection when self._positivity is set.

        Reference: blind_pam_test_dxw_v6.m lines 93-99: gradu = gradudata +
        lambda*(TVOP' * sign(TVOP*u)).
        """

        WA = self.k_hat.reshape(-1, 1) * self.M
        grad_data = WA.T @ (WA @ self.x_hat - self.y)
        grad_x = grad_data + self.lambda_tv * modelUtils.gradAdj(np.sign(modelUtils.gradFwd(self.x_hat)))

        if self._adaptive_step:
            step = self._step_scale_x / max(1e-31, np.max(np.abs(grad_x)))
        else:
            step = self._step_scale_x
        self.x_hat = self.x_hat - step * grad_x

        if self._positivity:
            self.x_hat = self.x_hat * (self.x_hat > 0)
