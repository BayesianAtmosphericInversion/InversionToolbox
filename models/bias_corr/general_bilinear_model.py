from abc import ABC, abstractmethod
from typing import Self

import numpy as np
import warnings
from tqdm import tqdm
from models.general_model import ConvergenceWarning
from models.model_user_interface import ModelUserInterface

class BilinearModelUserInterface(ModelUserInterface, ABC):
    """
    Abstract class that contains a general programmer-interface for models that
    wrap an inner model with an outer, alternating-loop correction step.

    Inherits the common bookkeeping and the fitted-values/history/rmse getters
    (getFittedValues, getHistory, rmse) from ModelUserInterface, and adds
    shared convergence-state scaffolding (_init_update, _reset_convergence_state)
    on top.

    fit() itself is left fully to subclasses due to different techniques used.
    model_inner is assumed to expose x_hat once fitted.
    """

    def __init__(self, model_inner,
                 iter_count: int = 100, reduced_iter_count_IM: int | None = 10,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 show_progress: bool = True,
                 reduced_warmup_IM: int | None = None) -> None:
        """
        Initialization of interface. Parameters influence fit.

        Parameters
        ----------
        model_inner : model used in fit method
            Concrete requirements depend on the family (see subclasses).
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 100.
        reduced_iter_count_IM : None/int, optional
            None = does no reduction.
            int = sets value of iter_count in model_inner to the value passed (after first iteration).
            The default is 10.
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
        reduced_warmup_IM : None/int, optional
            None = does no reduction (compatible with models without warmup).
            int = sets value of warmup in model_inner to the value passed (after first iteration).
            Set this parameter to non-None value only for Gibbs inner model.
            The default is None.
        """

        super().__init__(iter_count=iter_count, generate_history=generate_history,
                          show_progress=show_progress)

        self.model_inner = model_inner
        self._reduced_iter_count = reduced_iter_count_IM
        self._reduced_warmup_IM = reduced_warmup_IM

        self._iter_convergence = -1
        self._flag_check_convergence = flag_check_convergence
        self._iter_check_history = convergence_limit_iter

        if self._flag_check_convergence:
            if self._iter_check_history > self._iter_count:
                raise ValueError("convergence_limit_iter must be lower or equal than self.iter_count")


    def _reset_convergence_state(self) -> None:
        """
        Reset convergence-tracking state so that a fit() call is judged only on its own
        iteration history, not on leftover values from a previous fit() call on this instance.

        Only resets the generic counter here; family-specific tracked quantities
        (e.g. Hh/Hv/Ht for BayesianBilinearModelUserInterface) are reset by the
        subclass override, which should call super()._reset_convergence_state() first.
        """

        self._iter_convergence = -1


    @abstractmethod
    def _fit_bias_corr(self) -> None:
        """
        Main function of fit. Does the outer-loop correction update itself.
        Implemented in child class.
        """

        raise NotImplementedError


    def _init_update(self, y: np.ndarray, M: np.ndarray) -> None:
        """
        Init before update. Sets up variables before optimization starts.

        Parameters
        ----------
        y : np.array, (p,)
            Vector of measurements.
        M : np.array, (p,n)
            SRS matrix of system.
        """

        self.x_hat = None

        self.M = np.array(M)
        self.p = self.M.shape[0]
        self.n = self.M.shape[1]

        # Init M_tilde
        self.M_tilde = self.M.copy()

        # Save y
        self.y = np.array(y).reshape(-1,1)


    @abstractmethod
    def fit(self, y: np.ndarray, M: np.ndarray, *args, **init_kwargs) -> Self:
        """
        Fit model on data. Implemented in child
        classes, since how model_inner should be called each outer iteration
        (inner-model fit() kwarg contracts differ by model) and what
        "correction" means differs by model.

        Parameters
        ----------
        y : np.array, (p,)
            Vector of measurements.
        M : np.array, (p,n)
            Data SRS matrix.
        *args, **init_kwargs
            Additional family-specific arguments forwarded to _init_update (e.g.
            Mh, Mv, Mt for BayesianBilinearModelUserInterface subclasses).

        Returns
        -------
        self
        """

        raise NotImplementedError


    @abstractmethod
    def _fitted_values(self) -> tuple:
        """
        Getter for fitted values. Implemented in child
        classes, since the shape/contents differ by family.
        """

        raise NotImplementedError


    @abstractmethod
    def predict(self, M: np.ndarray, *args, **predict_kwargs) -> np.ndarray | tuple[np.ndarray, ...]:
        """
        Method used to predict using the fitted model. Implemented
        in child classes, since the required arguments (e.g.
        Mh/Mv/Mt) and return shape (e.g. with/without a std-dev band) differ by
        model.

        Parameters
        ----------
        M : np.array, (p, n)
            SRS matrix to predict upon.
            Matrix must match shape with fitted M.
        *args, **predict_kwargs
            Additional model-specific arguments (e.g. Mh, Mv, Mt).

        Raises
        ------
        ValueError
            If model was not fitted.
        """

        raise NotImplementedError


    def _convergence_hist(self) -> None:
        """
        Historization for convergence. Default unimplemented -- implemented in
        child classes, since the tracked quantities differ by family.
        """

        pass


    def _convergence_check(self) -> None:
        """
        Check of convergence based on stored history. Default unimplemented --
        implemented in child classes, since the tracked quantities differ by family.
        """

        pass


class BayesianBilinearModelUserInterface(BilinearModelUserInterface):
    """
    Bilinear-model family used by ElasticBilinearModel/ElasticGPBilinearModel:
    wraps a BayesianModelUserInterface inner model, corrected via three
    spatiotemporal bias-correction matrices (Hh, Hv, Ht).

    model_inner is assumed to contain x_hat, sigma_x_hat, xxT_hat and omega_hat.
    """

    def __init__(self, model_inner, iter_count: int = 100, reduced_iter_count_IM: int | None = 10,
                 generate_history: bool = True,
                 flag_check_convergence: bool = True, convergence_limit_iter: int = 20,
                 correct_positivity_sigma: bool = False, show_progress: bool = True,
                 reduced_warmup_IM: int | None = None) -> None:
        """
        Initialization of interface. Parameters influence fit.

        Parameters
        ----------
        model_inner : child of BayesianModelUserInterface
            model used in fit method.
            For Gibbs inner model, please do not forget to change defaults appropriately
            (reduced_iter_count_IM must stay larger than reduced_warmup_IM).
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 100.
        reduced_iter_count_IM : None/int, optional
            None = does no reduction.
            int = sets value of iter_count in model_inner to the value passed (after first iteration).
            The default is 10.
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
        correct_positivity_sigma : bool, optional
            Whether or not to correct positivity.
            The default is False.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is True.
        reduced_warmup_IM : None/int, optional
            None = does no reduction (compatible with models without warmup).
            int = sets value of warmup in model_inner to the value passed (after first iteration).
            Set this parameter to non-None value only for Gibbs inner model.
            The default is None.
        """

        super().__init__(model_inner, iter_count=iter_count, reduced_iter_count_IM=reduced_iter_count_IM,
                     generate_history = generate_history,
                     flag_check_convergence=flag_check_convergence, convergence_limit_iter=convergence_limit_iter,
                     show_progress=show_progress, reduced_warmup_IM = reduced_warmup_IM )

        self._correct_positivity_sigma = correct_positivity_sigma

        self._convergence_x_prev = None
        self._convergence_x_movement = 0.0
        self._convergence_Hh_prev = None
        self._convergence_Hh_movement = 0.0
        self._convergence_Hv_prev = None
        self._convergence_Hv_movement = 0.0
        self._convergence_Ht_prev = None
        self._convergence_Ht_movement = 0.0
        self._convergence_omega_prev = None
        self._convergence_omega_movement = 0.0
        self._allowed_deviance = 0.05
        self._allowed_deviance_norm_x = 0.01


    def _reset_convergence_state(self) -> None:
        """
        Reset convergence-tracking state so that a fit() call is judged only on its own
        iteration history, not on leftover values from a previous fit() call on this instance.
        """

        super()._reset_convergence_state()
        self._convergence_x_prev = None
        self._convergence_x_movement = 0.0
        self._convergence_Hh_prev = None
        self._convergence_Hh_movement = 0.0
        self._convergence_Hv_prev = None
        self._convergence_Hv_movement = 0.0
        self._convergence_Ht_prev = None
        self._convergence_Ht_movement = 0.0
        self._convergence_omega_prev = None
        self._convergence_omega_movement = 0.0


    def _init_update(self, y: np.ndarray, M: np.ndarray, Mh: np.ndarray, Mv: np.ndarray, Mt: np.ndarray) -> None:
        """
        Init before update. Sets up variables before optimization starts.
        Splitted from init as this requires y and all M matricies.

        Parameters
        ----------
        y : np.array, (p,)
            vector of measurements.
        M : np.array, (p,n)
            SRS matrix of system.
        Mh : np.array, (p,n)
            Horizontal SRS matrix of system.
        Mv : np.array, (p,n)
            Vertical SRS matrix of system.
        Mt : np.array, (p,n)
            Time SRS matrix of system.
        """

        super()._init_update(y, M)

        self.omega_hat = None
        self.x_hat, self.sigma_x_hat, self.omega_hat, self.xxT_hat = None, None, None, None

        # Save Ms
        self.Mh, self.Mv, self.Mt = np.array(Mh), np.array(Mv), np.array(Mt)

        # Init MTM_tilde (Bayesian-specific second moment)
        self.MTM_tilde = self.M_tilde.T @ self.M_tilde


    def fit(self, y: np.ndarray, M: np.ndarray, Mh: np.ndarray, Mv: np.ndarray, Mt: np.ndarray) -> Self:
        """
        Fit model on data: alternates fitting model_inner (the Bayesian x-update)
        with the subclass's own spatiotemporal correction update.

        Parameters
        ----------
        y : np.array, (p,)
            Vector of measurements.
        M : np.array, (p,n)
            Data SRS matrix.
        Mh : np.array, (p,n)
            Horizontal SRS matrix of system.
        Mv : np.array, (p,n)
            Vertical SRS matrix of system.
        Mt : np.array, (p,n)
            Time SRS matrix of system.

        Returns
        -------
        self
        """

        self._init_update(y, M, Mh, Mv, Mt)

        if self._flag_check_convergence:
            self._reset_convergence_state()

        if self._generate_history:
            self._init_history()

        skip_init = False

        # Only the outer loop reports progress; silence the inner model's own bar
        self.model_inner._show_progress = False

        for iter_i in tqdm(range(self._iter_count), disable=not self._show_progress, desc="Bias correction fit"):
            # Fit inner model for one outer iteration, passing the bilinear-specific
            self.model_inner = self.model_inner.fit(y, self.M_tilde, MTM=self.MTM_tilde,
                                                      omega_hat=self.omega_hat, skip_standard_init=skip_init)

            # Pull x_hat, sigma_x_hat, omega_hat (via getFittedValues()) and xxT_hat
            self.x_hat, self.sigma_x_hat, self.omega_hat = self.model_inner.getFittedValues()
            self.xxT_hat = self.model_inner.xxT_hat
            self.x_hat = self.x_hat.reshape(-1, 1)

            if self._reduced_iter_count is not None:
                self.model_inner._iter_count = self._reduced_iter_count

            if self._reduced_warmup_IM is not None:
                self.model_inner.warmup = self._reduced_warmup_IM

            self._fit_bias_corr()

            skip_init = True

            if self._flag_check_convergence:
                if iter_i >= self._iter_count - self._iter_check_history:
                    self._convergence_hist()

            if self._generate_history:
                self._update_history()

        if self._generate_history:
            self._history = self.history
        self._fitted = True

        if self._flag_check_convergence:
            if self._iter_count >= self._iter_check_history:
                self._convergence_check()
            else:
                # Not enough iterations this call to fill the convergence-check window:
                # skip rather than compare against unset (None) history slots or silently
                # report convergence with no evidence for it.
                warnings.simplefilter("always", ConvergenceWarning)
                warnings.warn(
                    f"Skipping convergence check: iter_count ({self._iter_count}) is smaller than "
                    f"convergence_limit_iter ({self._iter_check_history}), so the check window "
                    "could not be filled this fit() call.",
                    ConvergenceWarning, stacklevel=2,
                )

        return self


    def _fitted_values(self) -> tuple[np.ndarray, np.ndarray, float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Getter for fitted values: x_hat, sigma_x_hat, omega_hat, bias_corr

        Returns
        -------
        mu_x : np.array, (n,)
            expected value of vector x.
        sigma_x : np.array, (n,n)
            expected value of sigma_x.
        omega_hat : double
            scalar representing accuracy of model (Inverse variance of noise).
        bias_corr : tuple of 3 np.array, each (p,)
            tuple of 3 bias correction coefficient vectors (Hh, Hv, Ht).
        """

        return self.x_hat.reshape(-1), self.sigma_x_hat, self.omega_hat, self.bias_corr


    def predict(self, M: np.ndarray, Mh: np.ndarray, Mv: np.ndarray, Mt: np.ndarray) -> np.ndarray:
        """
        Method used to predict using estimated mu_x and sigma_x.

        Parameters
        ----------
        M : np.array, (p, n)
            SRS matrix to predict upon.
            Matrix must match shape with fitted M.
        Mh : np.array, (p,n)
            Horizontal SRS matrix.
            Matrix must match shape with fitted M.
        Mv : np.array, (p,n)
            Vertical SRS matrix.
            Matrix must match shape with fitted M.
        Mt : np.array, (p,n)
            Time SRS matrix.
            Matrix must match shape with fitted M.

        Raises
        ------
        ValueError
            If model was not fitted.

        Returns
        -------
        y_hat : np.array, (p,)
            Prediction of y.
        """

        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        mu_x, _, _, bias_corr = self._fitted_values()
        Mtilde = M + bias_corr[0].reshape(-1,1) * Mh + bias_corr[1].reshape(-1,1) * Mv + bias_corr[2].reshape(-1,1) * Mt
        predict = Mtilde @ (mu_x.reshape(-1,1))
        return predict.reshape(-1)


    def _convergence_hist(self) -> None:
        """
        Historization for convergence.

        Accumulates the L1 movement of x_hat, omega_hat and the Hh/Hv/Ht bias-correction
        vectors between consecutive iterations of the check window, instead of storing
        every snapshot -- see VBLinearBayesian._convergence_hist (models/vb_lin/vb_linear_bayesian.py)
        for why this matters: an aggregate sum/norm can stay constant while the correction
        keeps shifting between measurements, which would hide real non-convergence.
        """

        self._iter_convergence = (self._iter_convergence + 1) % self._iter_check_history

        x_now = self.x_hat.reshape(-1)
        if self._convergence_x_prev is not None:
            self._convergence_x_movement += np.linalg.norm(x_now - self._convergence_x_prev, 1)
        self._convergence_x_prev = x_now.copy()

        omega_now = self.omega_hat
        if self._convergence_omega_prev is not None:
            self._convergence_omega_movement += abs(omega_now - self._convergence_omega_prev)
        self._convergence_omega_prev = omega_now

        Hh_now = self.hh_hat.reshape(-1)
        if self._convergence_Hh_prev is not None:
            self._convergence_Hh_movement += np.linalg.norm(Hh_now - self._convergence_Hh_prev, 1)
        self._convergence_Hh_prev = Hh_now.copy()

        Hv_now = self.hv_hat.reshape(-1)
        if self._convergence_Hv_prev is not None:
            self._convergence_Hv_movement += np.linalg.norm(Hv_now - self._convergence_Hv_prev, 1)
        self._convergence_Hv_prev = Hv_now.copy()

        Ht_now = self.ht_hat.reshape(-1)
        if self._convergence_Ht_prev is not None:
            self._convergence_Ht_movement += np.linalg.norm(Ht_now - self._convergence_Ht_prev, 1)
        self._convergence_Ht_prev = Ht_now.copy()


    def _convergence_check(self) -> None:
        """
        Check of convergence based on the cumulative movement of x_hat, omega_hat and the
        Hh/Hv/Ht bias-correction vectors across the check window, relative to their final
        (most recent) value.
        """

        converged_x = self._convergence_x_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_x_prev, 1)
        converged_omega = self._convergence_omega_movement <= self._allowed_deviance * abs(self._convergence_omega_prev)
        converged_Hh = self._convergence_Hh_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_Hh_prev, 1)
        converged_Hv = self._convergence_Hv_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_Hv_prev, 1)
        converged_Ht = self._convergence_Ht_movement <= self._allowed_deviance_norm_x * np.linalg.norm(self._convergence_Ht_prev, 1)

        # To force visibilty of warning
        warnings.simplefilter("always", ConvergenceWarning)

        if not converged_x:
            warnings.warn("Not converged on sum of elements of x_hat. " "(Difference larger than 1%.)", ConvergenceWarning,stacklevel=3)
        if not converged_omega:
            warnings.warn("Not converged on omega_hat. " "(Difference larger than 5%.)", ConvergenceWarning,stacklevel=3)
        if not converged_Hh:
            warnings.warn("Not converged on sum of elements of Hh_hat. " "(Difference larger than 1%.)", ConvergenceWarning,stacklevel=3)
        if not converged_Hv:
            warnings.warn("Not converged on sum of elements of Hv_hat. " "(Difference larger than 1%.)", ConvergenceWarning,stacklevel=3)
        if not converged_Ht:
            warnings.warn("Not converged on sum of elements of Ht_hat. " "(Difference larger than 1%.)", ConvergenceWarning,stacklevel=3)
