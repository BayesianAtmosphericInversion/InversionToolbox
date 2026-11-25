"""
Root interface (ModelUserInterface) shared by every model family.
Check the class description for more details.
"""

from abc import ABC, abstractmethod
from typing import Self

import numpy as np


class ModelUserInterface(ABC):
    """
    Abstract class that contains the minimal general programmer-interface shared
    by every model family in the toolbox (e.g. Bayesian VB/Gibbs models and
    point-estimate deconvolution models).

    Implements the common bookkeeping (fitted flag, iteration count, history
    tracking) and the public fit/predict/getFittedValues/getHistory contract.
    Family-specific behaviour (e.g. posterior covariance for Bayesian models,
    which point-estimate models do not have) is implemented by the direct
    children of this class, not here.
    """

    def __init__(self, iter_count: int = 100,
                 generate_history: bool = True,
                 show_progress: bool = True) -> None:
        """
        Initialization of interface. Parameters influence fit.

        Parameters
        ----------
        iter_count : int, optional
            Number of iterations of fit-loop.
            The default is 100.
        generate_history : bool, optional
            Whether or not to track history.
            The default is True.
        show_progress : bool, optional
            Whether or not to display a tqdm progress bar during fit.
            The default is True.
        """

        self._fitted = False
        self._iter_count = iter_count
        self._show_progress = show_progress

        self._generate_history = generate_history
        self._history = None
        # Filled during fit() by _init_history()/_update_history() when generate_history=True
        self.history = None


    @abstractmethod
    def fit(self, y: np.ndarray, M: np.ndarray, **kwargs) -> Self:
        """
        Main loop of the algorithm. To be implemented in child classes.

        Parameters
        ----------
        y : np.array, (p,)
            measurements, assumed: y = Mx + epsilon.
        M : np.array, (p,n)
            SRS matrix (matrix of linear system).
        **kwargs
            Additional model-family-specific fit parameters.
        """

        raise NotImplementedError


    @abstractmethod
    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Method used to predict using the fitted model. To be implemented in child classes.

        Parameters
        ----------
        M : np.array, (p, n)
            SRS matrix to predict upon.
            Matrix must match at least with n to the matrix model was fitted upon.
        """

        raise NotImplementedError


    @abstractmethod
    def _fitted_values(self) -> tuple:
        """
        Getter for fitted values, used by getFittedValues(). To be implemented in child classes.

        Returns
        -------
        tuple
            Fitted quantities, contents/shape are model-family-specific.
        """

        raise NotImplementedError


    def getFittedValues(self) -> tuple:
        """
        Method for retrieving fitted values.

        Exact contents/shape are model-family-specific and defined by each
        model's _fitted_values() (e.g. Bayesian models return
        (mu_x, sigma_x, omega_hat); point-estimate models need not return a
        covariance or noise-precision term).

        Raises
        ------
        ValueError
            If model is not fitted, results in an error.

        Returns
        -------
        tuple
            Fitted quantities, as defined by the concrete model's _fitted_values().
        """

        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        return self._fitted_values()


    def getHistory(self) -> dict:
        """
        Method for retriving history.

        Raises
        ------
        ValueError
            If model was not fitted or was fitted without history generation.

        Returns
        -------
        history : dict
            dictionary containing lists as definied in history init and update.
        """

        if not self._generate_history:
            raise ValueError("Model needs to be fitted with generate_history=True to be able to draw from history")
        if not self._fitted:
            raise ValueError("Model needs to be fitted to access history")
        return self._history


    def rmse(self, y: np.ndarray, M: np.ndarray, *args, **predict_kwargs) -> float:
        """
        Root-mean-square error between predict(M, ...) and y.

        A quick scalar for comparing fits. It is recommended to be paired with
        visualisations from general_utils.viz_tools, since a single number can't
        capture everything that matters for a source-inversion fit.

        Parameters
        ----------
        y : np.array, (p,)
            Observed measurements to compare the prediction against.
        M : np.array, (p,n)
            SRS matrix to predict upon (see predict()).
        *args, **predict_kwargs
            Additional family-specific arguments forwarded to predict() (e.g.
            Mh, Mv, Mt).

        Raises
        ------
        ValueError
            If model is not fitted, results in an error.

        Returns
        -------
        float
            sqrt(mean((y - y_hat)^2)).
        """

        if not self._fitted:
            raise ValueError("Model needs to be fitted to access fitted values")
        y_hat = self.predict(M, *args, **predict_kwargs)
        return float(np.sqrt(np.mean((np.asarray(y).reshape(-1) - np.asarray(y_hat).reshape(-1)) ** 2)))
