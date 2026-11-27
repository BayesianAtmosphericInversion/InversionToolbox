"""
Bilinear model interface (BilinearModelUserInterface), root of all bias-correction wrappers.
Check the class description for more details.
"""

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from inversion_toolbox.models.model_user_interface import ModelUserInterface

class BilinearModelUserInterface(ModelUserInterface, ABC):
    """
    Abstract class for models that wrap an inner model (model_inner, expected to expose x_hat once fitted)
    with an outer, alternating-loop correction step.

    Adds shared convergence-state scaffolding (_init_update, _reset_convergence_state) to the bookkeeping and
    getters of ModelUserInterface. fit() is left to the two sub-families, bayesian_bias_corr/ (Bayesian bilinear
    models) and optimisation_bias_corr/ (optimisation bilinear models), as their techniques differ.
    
    Subclasses live in two sub-families:
        bayesian_bias_corr/ - Bayesian bilinear models
        optimisation_bias_corr/ - Optimisation bilinear models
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
        model_inner : ModelUserInterface
            Model used in fit method.
            Concrete requirements depend on the family (see subclasses).
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 100.
        reduced_iter_count_IM : int or None, optional
            None = does no reduction.
            int = sets value of iter_count in model_inner to the value passed (after first iteration).
            The default is 10.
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
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is True.
        reduced_warmup_IM : int or None, optional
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

        # Data and estimates (set in _init_update, which requires y and M, and during fit)
        self.y = None
        self.M = None
        self.p, self.n = None, None
        self.M_tilde = None
        self.x_hat = None

        if self._flag_check_convergence:
            if self._iter_check_history > self._iter_count:
                raise ValueError("convergence_limit_iter must be lower or equal than self.iter_count")


    def _reset_convergence_state(self) -> None:
        """
        Reset convergence-tracking state so that a fit() call is judged only on its own
        iteration history, not on leftover values from a previous fit() call on this instance.

        Only resets the generic counter here; family-specific tracked quantities
        (e.g. Hh/Hv/Ht for BayesianBilinear, h_hat for OptimisationBilinear) are reset by the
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
        Init before update. Sets up variables before optimisation starts.

        Parameters
        ----------
        y : np.ndarray, (p,)
            Vector of measurements.
        M : np.ndarray, (p,n)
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
        y : np.ndarray, (p,)
            Vector of measurements.
        M : np.ndarray, (p,n)
            Data SRS matrix.
        *args, **init_kwargs
            Additional family-specific arguments forwarded to _init_update (e.g.
            Mh, Mv, Mt for BayesianBilinear subclasses).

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
        M : np.ndarray, (p, n)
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


    def _convergence_check(self) -> None:
        """
        Check of convergence based on stored history. Default unimplemented --
        implemented in child classes, since the tracked quantities differ by family.
        """
