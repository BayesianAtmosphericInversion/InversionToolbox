import numpy as np

from models.optimization.GeneralPamilt import GeneralPamilt


class PamiltLasso(GeneralPamilt):
    """
    PAMILT variant using a pure L1-norm (lasso) x-update, dropping the TV term.

    Reference: blind_pam_test_dxw_v6.m, 'lasso' branch of the finallossfunc switch
    (lines 86-92). Overrides only _update_x; kernel handling, init, fit, predict
    and history are all inherited unchanged from GeneralPamilt. Unlike
    PamiltLassoTV, this variant has no L1/TV mix to configure (lambda_tv weights
    the full, single L1 term directly).
    """

    def _update_x(self) -> None:
        """
        Gradient step on x_hat using a pure L1-norm penalty (no TV term), followed
        by a positivity projection when self._positivity is set.

        Reference: blind_pam_test_dxw_v6.m lines 86-92: gradu = gradudata +
        lambda*sign(u).
        """

        WA = self.k_hat.reshape(-1, 1) * self.M
        grad_data = WA.T @ (WA @ self.x_hat - self.y)
        grad_x = grad_data + self.lambda_tv * np.sign(self.x_hat)

        if self._adaptive_step:
            step = self._step_scale_x / max(1e-31, np.max(np.abs(grad_x)))
        else:
            step = self._step_scale_x
        self.x_hat = self.x_hat - step * grad_x

        if self._positivity:
            self.x_hat = self.x_hat * (self.x_hat > 0)
