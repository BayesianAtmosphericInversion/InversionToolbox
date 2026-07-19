import numpy as np

from models.optimization.GeneralPamilt import GeneralPamilt


class PamiltNoRegu(GeneralPamilt):
    """
    PAMILT variant using no regularization at all on the x-update (pure data-fit
    gradient descent).

    Reference: blind_pam_test_dxw_v6.m, 'noregu' branch of the finallossfunc switch
    (lines 100-103). Overrides only _update_x; kernel handling, init, fit, predict
    and history are all inherited unchanged from GeneralPamilt.

    Note: lambda_tv (inherited from GeneralPamilt) has no effect here -- there is
    no regularization term for it to weight. The MATLAB reference also uses a
    larger default step scale for this branch (sfu=5e-3 rather than
    'lassotv'/'lasso'/'anisotv's 1e-3), reproduced as this class's step_scale_x
    default.
    """

    def __init__(self, *args, **kwargs) -> None:
        """
        Same parameters as GeneralPamilt.__init__, except step_scale_x defaults to
        5e-3 (blind_pam_test_dxw_v6.m 'noregu' branch's sfu) instead of 1e-3.
        """

        kwargs.setdefault("step_scale_x", 5e-3)
        super().__init__(*args, **kwargs)


    def _update_x(self) -> None:
        """
        Gradient step on x_hat using only the data-fit term (no regularization),
        followed by a positivity projection when self._positivity is set.

        Reference: blind_pam_test_dxw_v6.m lines 100-103: gradu = gradudata.
        """

        WA = self.k_hat.reshape(-1, 1) * self.M
        grad_x = WA.T @ (WA @ self.x_hat - self.y)

        if self._adaptive_step:
            step = self._step_scale_x / max(1e-31, np.max(np.abs(grad_x)))
        else:
            step = self._step_scale_x
        self.x_hat = self.x_hat - step * grad_x

        if self._positivity:
            self.x_hat = self.x_hat * (self.x_hat > 0)
