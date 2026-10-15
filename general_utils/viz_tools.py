import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.cm as cm
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.patches import FancyBboxPatch

import models.model_utils as model_utils

# cartopy is a soft dependency: only plot_predicted_shifts (and related functions) need it
# cartopy's absence doesn't block the rest of functions.
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import cartopy.mpl.ticker as cticker
    _HAS_CARTOPY = True
except ImportError:
    _HAS_CARTOPY = False


def plot_minimalistic(x_hat: np.ndarray,
                      sigma_x_hat: np.ndarray,
                      omega_hat: float,
                      title_plot: str = "Estimate of x",
                      x_true: np.ndarray | None = None
) -> tuple[Figure, Axes]:
    """
    Plot x_hat with 1 std as estimated as diagonal of sigma_x_hat.
    Optionally: compare with x_true

    Parameters
    ----------
    x_hat : np.array (p,)
        Estimation of x.
    sigma_x_hat : np.array (p,p)
        Estimation of sigma_x to plot uncertainty.
    omega_hat : double
        Estimation of omega.
    title_plot : string, optional
        Title of the main plot.
        The default is "Estimate of x".
    x_true : np.array (p,), optional
        x_true to plot for comparison with x_hat if passed.
        The default is None.

    Returns
    -------
    fig : Figure
    ax : Axes
    """

    plt.rc("font", size=12)
    plt.rc("axes", titlesize=16)
    plt.rc("axes", labelsize=16)

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))


    x_index = range(1, len(x_hat)+1)
    ax.plot(x_index, x_hat, color='blue', label="x_hat")
    unc_1 = x_hat + np.sqrt(np.diag(sigma_x_hat))
    unc_2 = x_hat - np.sqrt(np.diag(sigma_x_hat))

    # ax.plot(unc_1,color = 'grey',linestyle='dashed')
    # ax.plot(unc_2,color = 'grey',linestyle='dashed')
    ax.fill_between(
        x_index,
        unc_2,
        unc_1,
        color='grey',
        alpha=0.3,
        label="1 std x_hat"
    )
    ax.set_title(title_plot)
    ax.set_xlabel("Source index")
    ax.set_ylabel("value (source term)")
    ax.set_xticks([t if t > 0 else 1 for t in ax.get_xticks()])
    ax.set_xlim(right=len(x_hat)+1)

    if x_true is not None:
        ax.plot(x_index, x_true, color='orange', label="x_true", linestyle='dashed')
    ax.legend()

    print(f"||x_hat||_1 = {np.linalg.norm(x_hat, 1)}")
    print(f"||x_hat||_2 = {np.linalg.norm(x_hat)}")
    if x_true is not None:
        print(f"MAE(x_hat, x_true) = {np.linalg.norm(x_hat-x_true, 1)/x_hat.shape[0]}")
        print(f"RMSE(x_hat, x_true) = {np.linalg.norm(x_hat-x_true)/np.sqrt(x_hat.shape[0])}")
    print(f"omega_hat = {omega_hat}")

    return fig, ax


def plot_basic(x_hat: np.ndarray,
                sigma_x_hat: np.ndarray,
                omega_hat: float,
                  hist_omega: list[float],
               title_plot: str = "Estimate of x",
                 x_true: np.ndarray | None = None
    ) -> tuple[Figure, np.ndarray]:
    """
    Same as plot_minimalistic + second plot of development of omega (as passed in hist_omega).

    Parameters
    ----------
    x_hat : np.array (p,)
        Estimation of x.
    sigma_x_hat : np.array (p,p)
        Estimation of sigma_x to plot uncertainty.
    omega_hat : double
        Estimation of omega.
    hist_omega : list
        Historic values of omega_hat.
    title_plot : string, optional
        Title of the main plot.
        The default is "Estimate of x".
    x_true : np.array (p,), optional
        x_true to plot for comparison with x_hat if passed.
        The default is None.

    Returns
    -------
    fig : Figure
    axs : np.array of Axes
    """

    plt.rc("font", size=12)
    plt.rc("axes", titlesize=16)
    plt.rc("axes", labelsize=16)
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))

    x_index = range(1, len(x_hat)+1)
    axs[0].plot(x_index, x_hat, color='blue', label="x_hat")
    unc_1 = x_hat + np.sqrt(np.diag(sigma_x_hat))
    unc_2 = x_hat - np.sqrt(np.diag(sigma_x_hat))

    # axs[0].plot(unc_1,color = 'grey',linestyle='dashed')
    # axs[0].plot(unc_2,color = 'grey',linestyle='dashed')
    axs[0].fill_between(
        x_index,
        unc_2,
        unc_1,
        color='grey',
        alpha=0.3,
        label="1 std x_hat"
    )
    axs[0].set_title(title_plot)
    axs[0].set_xlabel("Source index")
    axs[0].set_ylabel("value (source term)")
    axs[0].set_xticks([t if t > 0 else 1 for t in axs[0].get_xticks()])
    axs[0].set_xlim(right=len(x_hat)+1)

    if x_true is not None:
        axs[0].plot(x_index, x_true, color='orange', label="x_true", linestyle='dashed')
    axs[0].legend()

    axs[1].plot(range(1, len(hist_omega)+1), hist_omega)
    axs[1].set_title("omega_hat development")
    axs[1].set_xlabel("Iteration")
    axs[1].set_xticks([t if t > 0 else 1 for t in axs[1].get_xticks()])
    axs[1].set_xlim(right=len(hist_omega)+1)
    axs[1].set_ylabel("value (precision estimation)")

    print(f"||x_hat||_1 = {np.linalg.norm(x_hat, 1)}")
    print(f"||x_hat||_2 = {np.linalg.norm(x_hat)}")
    if x_true is not None:
        print(f"MAE(x_hat, x_true) = {np.linalg.norm(x_hat-x_true, 1)/x_hat.shape[0]}")
        print(f"RMSE(x_hat, x_true) = {np.linalg.norm(x_hat-x_true)/np.sqrt(x_hat.shape[0])}")
    print(f"omega_hat = {omega_hat}")

    return fig, axs


def plot_extended(x_hat: np.ndarray,
                  sigma_x_hat: np.ndarray,
                  omega_hat: float,
                  hist_omega: list[float],
                  V_hat: np.ndarray | None,
                  y_observed: np.ndarray,
                  y_predict: np.ndarray,
                  title_plot: str = "Estimate of x",
                  x_true: np.ndarray | None = None,
                  data_fit_low_lim: float | None = None,
                  data_fit_high_lim: float | None = None,
                  log_scale: bool = False,
                  min_value: float | None = None
) -> tuple[Figure, np.ndarray]:
    """
    Same as plot_basic + scatter plot of data fit and diagonal of V_hat.

    Parameters
    ----------
    x_hat : np.array (p,)
        Estimation of x.
    sigma_x_hat : np.array (p,p)
        Estimation of sigma_x to plot uncertainty.
    omega_hat : double
        Estimation of omega.
    hist_omega : list
        Historic values of omega_hat.
    V_hat : np.array (p,p) or None
        Estimated V matrix; if None the subplot is hidden.
    y_observed : np.array (n,)
        Observed measurements.
    y_predict : np.array (n,)
        Predicted measurements from fitted model.
    title_plot : string, optional
        Title of the main plot.
        The default is "Estimate of x".
    x_true : np.array (p,), optional
        x_true to plot for comparison with x_hat if passed.
        The default is None.
    data_fit_low_lim : double, optional
        Lower axis limit for the data fit scatter plot.
        The default is None, which sets it to 1.1 * min(0, y_observed, y_predict)
        over the plotted points (so all-positive data keeps 0 as the lower bound).
        Must be positive when log_scale=True.
    data_fit_high_lim : double, optional
        Upper axis limit for the data fit scatter plot.
        The default is None, which sets it to 1.1 * max(y_observed, y_predict)
        over the plotted points.
    log_scale : bool, optional
        If True, both axes of the data fit scatter plot use log scale.
        The default is False.
    min_value : double, optional
        If not None, drops all y-values lower than this value for data fit scatter plot.
        The default is None.

    Returns
    -------
    fig : Figure
    axs : np.array of Axes
    """

    plt.rc("font", size=12)
    plt.rc("axes", titlesize=16)
    plt.rc("axes", labelsize=16)
    fig, axs = plt.subplots(2, 2, figsize=(15, 12))

    x_index = range(1, len(x_hat)+1)
    axs[0,0].plot(x_index, x_hat, color='blue', label="x_hat")
    unc_1 = x_hat + np.sqrt(np.diag(sigma_x_hat))
    unc_2 = x_hat - np.sqrt(np.diag(sigma_x_hat))

    axs[0,0].fill_between(
        x_index,
        unc_2,
        unc_1,
        color='grey',
        alpha=0.3,
        label="1 std x_hat"
    )
    axs[0,0].set_title(title_plot)
    axs[0,0].set_xlabel("Source index")
    axs[0,0].set_ylabel("value (source term)")
    axs[0,0].set_xticks([t if t > 0 else 1 for t in axs[0,0].get_xticks()])
    axs[0,0].set_xlim(right=len(x_hat)+1)

    if x_true is not None:
        axs[0,0].plot(x_index, x_true, color='orange', label="x_true", linestyle='dashed')
    axs[0,0].legend()

    axs[0,1].plot(range(1, len(hist_omega)+1), hist_omega)
    axs[0,1].set_title("omega_hat development")
    axs[0,1].set_xlabel("Iteration")
    axs[0,1].set_xticks([t if t > 0 else 1 for t in axs[0,1].get_xticks()])
    axs[0,1].set_xlim(right=len(hist_omega)+1)
    axs[0,1].set_ylabel("value omega_hat (precision estimation)")

    y_plot_obs = None
    y_plot_predict = None
    if min_value is not None:
        y_plot_obs = y_observed[y_observed > min_value]
        y_plot_predict = y_predict[y_observed > min_value]
    else:
        y_plot_obs = y_observed
        y_plot_predict = y_predict

    if data_fit_low_lim is None:
        data_fit_low_lim = 1.1 * min(0.0, np.min(y_plot_obs), np.min(y_plot_predict))
    if data_fit_high_lim is None:
        data_fit_high_lim = 1.1 * max(np.max(y_plot_obs), np.max(y_plot_predict))

    axs[1,0].scatter(y_plot_obs, y_plot_predict, label="data fit")
    axs[1,0].set_xlim(data_fit_low_lim,data_fit_high_lim)
    axs[1,0].set_ylim(data_fit_low_lim,data_fit_high_lim)
    if log_scale:
        axs[1,0].set_xscale("log")
        axs[1,0].set_yscale("log")

    shared_ticks = axs[1,0].get_xticks()
    axs[1,0].set_xticks(shared_ticks)
    axs[1,0].set_yticks(shared_ticks)
    axs[1,0].set_xlim(data_fit_low_lim, data_fit_high_lim)
    axs[1,0].set_ylim(data_fit_low_lim, data_fit_high_lim)

    lims = [
        np.min([axs[1,0].get_xlim(), axs[1,0].get_ylim()]),  # min of both axes
        np.max([axs[1,0].get_xlim(), axs[1,0].get_ylim()]),  # max of both axes
    ]
    axs[1,0].plot(lims, lims, color="green", linestyle="dashed", label="perfect fit")
    axs[1,0].set_xlabel("y observed")
    axs[1,0].set_ylabel("y predicted")
    axs[1,0].legend()
    axs[1,0].set_title("Data fit - scatter plot")

    if V_hat is None:
        fig.delaxes(axs[1,1])
    else:
        axs[1,1].plot(range(1, len(np.diag(V_hat))+1), np.diag(V_hat))
        axs[1,1].set_title("diag(V_hat)")
        axs[1,1].set_xlabel("Source index")
        axs[1,1].set_ylabel("value diag(V)")
        axs[1,1].set_xticks([t if t > 0 else 1 for t in axs[1,1].get_xticks()])
        axs[1,1].set_xlim(right=len(np.diag(V_hat))+1)

    print(f"||x_hat||_1 = {np.linalg.norm(x_hat, 1)}")
    print(f"||x_hat||_2 = {np.linalg.norm(x_hat)}")
    if x_true is not None:
        print(f"MAE(x_hat, x_true) = {np.linalg.norm(x_hat-x_true, 1)/x_hat.shape[0]}")
        print(f"RMSE(x_hat, x_true) = {np.linalg.norm(x_hat-x_true)/np.sqrt(x_hat.shape[0])}")
    print(f"MAE(y_predict, y_observed) = {np.linalg.norm(y_predict-y_observed, 1)/y_predict.shape[0]}")
    print(f"RMSE(y_predict, y_observed) = {np.linalg.norm(y_predict-y_observed)/np.sqrt(y_predict.shape[0])}")
    print(f"omega_hat = {omega_hat}")
    if V_hat is not None:
        print(f"Min diag(V_hat) = {min(np.diag(V_hat))}")
        print(f"Max diag(V_hat) = {max(np.diag(V_hat))}")

    return fig, axs


def plot_pamilt(x_hat: np.ndarray,
                x_hat_history: list[np.ndarray],
                y_observed: np.ndarray,
                y_predict: np.ndarray,
                h_hat: np.ndarray | None = None,
                title_plot: str = "Estimate of x",
                x_true: np.ndarray | None = None,
                data_fit_low_lim: float | None = None,
                data_fit_high_lim: float | None = None,
                log_scale: bool = False,
                min_value: float | None = None
) -> tuple[Figure, np.ndarray]:
    """
    2x2 diagnostic plot for PAMILT-style point-estimate models (no covariance/omega_hat).

    (top-left) estimate of x_hat, as in plot_extended but without an uncertainty band.
    (top-right) development of ||x_hat||_1 over fit iterations.
    (bottom-left) scatter plot of data fit, same as plot_extended.
    (bottom-right) h_hat (correction coefficients); subplot hidden if h_hat is None.

    Parameters
    ----------
    x_hat : np.array (n,)
        Estimation of x (point estimate, no covariance).
    x_hat_history : list of np.array (n,)
        Historic values of x_hat across fit iterations (e.g. model.getHistory()["x_hat"]),
        used for the ||x_hat||_1 development plot.
    y_observed : np.array (p,)
        Observed measurements.
    y_predict : np.array (p,)
        Predicted measurements from fitted model.
    h_hat : np.array (p,), optional
        Estimated correction coefficients; if None the subplot is hidden.
        The default is None.
    title_plot : string, optional
        Title of the main plot.
        The default is "Estimate of x".
    x_true : np.array (n,), optional
        x_true to plot for comparison with x_hat if passed.
        The default is None.
    data_fit_low_lim : double, optional
        Lower axis limit for the data fit scatter plot.
        The default is None, which sets it to 1.1 * min(0, y_observed, y_predict)
        over the plotted points (so all-positive data keeps 0 as the lower bound).
        Must be positive when log_scale=True.
    data_fit_high_lim : double, optional
        Upper axis limit for the data fit scatter plot.
        The default is None, which sets it to 1.1 * max(y_observed, y_predict)
        over the plotted points.
    log_scale : bool, optional
        If True, both axes of the data fit scatter plot use log scale.
        The default is False.
    min_value : double, optional
        If not None, drops all y-values lower than this value for data fit scatter plot.
        The default is None.

    Returns
    -------
    fig : Figure
    axs : np.array of Axes
    """

    plt.rc("font", size=12)
    plt.rc("axes", titlesize=16)
    plt.rc("axes", labelsize=16)
    fig, axs = plt.subplots(2, 2, figsize=(15, 12))

    x_index = range(1, len(x_hat)+1)
    axs[0,0].plot(x_index, x_hat, color='blue', label="x_hat")
    axs[0,0].set_title(title_plot)
    axs[0,0].set_xlabel("Source index")
    axs[0,0].set_ylabel("value (source term)")
    axs[0,0].set_xticks([t if t > 0 else 1 for t in axs[0,0].get_xticks()])
    axs[0,0].set_xlim(right=len(x_hat)+1)

    if x_true is not None:
        axs[0,0].plot(x_index, x_true, color='orange', label="x_true", linestyle='dashed')
    axs[0,0].legend()

    l1_hist = [np.linalg.norm(x_i, 1) for x_i in x_hat_history]
    axs[0,1].plot(range(1, len(l1_hist)+1), l1_hist)
    axs[0,1].set_title("||x_hat||_1 development")
    axs[0,1].set_xlabel("Iteration")
    axs[0,1].set_xticks([t if t > 0 else 1 for t in axs[0,1].get_xticks()])
    axs[0,1].set_xlim(right=len(l1_hist)+1)
    axs[0,1].set_ylabel("||x_hat||_1")

    y_plot_obs = None
    y_plot_predict = None
    if min_value is not None:
        y_plot_obs = y_observed[y_observed > min_value]
        y_plot_predict = y_predict[y_observed > min_value]
    else:
        y_plot_obs = y_observed
        y_plot_predict = y_predict

    if data_fit_low_lim is None:
        data_fit_low_lim = 1.1 * min(0.0, np.min(y_plot_obs), np.min(y_plot_predict))
    if data_fit_high_lim is None:
        data_fit_high_lim = 1.1 * max(np.max(y_plot_obs), np.max(y_plot_predict))

    axs[1,0].scatter(y_plot_obs, y_plot_predict, label="data fit")
    axs[1,0].set_xlim(data_fit_low_lim,data_fit_high_lim)
    axs[1,0].set_ylim(data_fit_low_lim,data_fit_high_lim)
    if log_scale:
        axs[1,0].set_xscale("log")
        axs[1,0].set_yscale("log")

    shared_ticks = axs[1,0].get_xticks()
    axs[1,0].set_xticks(shared_ticks)
    axs[1,0].set_yticks(shared_ticks)
    axs[1,0].set_xlim(data_fit_low_lim, data_fit_high_lim)
    axs[1,0].set_ylim(data_fit_low_lim, data_fit_high_lim)

    lims = [
        np.min([axs[1,0].get_xlim(), axs[1,0].get_ylim()]),  # min of both axes
        np.max([axs[1,0].get_xlim(), axs[1,0].get_ylim()]),  # max of both axes
    ]
    axs[1,0].plot(lims, lims, color="green", linestyle="dashed", label="perfect fit")
    axs[1,0].set_xlabel("y observed")
    axs[1,0].set_ylabel("y predicted")
    axs[1,0].legend()
    axs[1,0].set_title("Data fit - scatter plot")

    if h_hat is None:
        fig.delaxes(axs[1,1])
    else:
        h_index = range(1, len(h_hat)+1)
        axs[1,1].plot(h_index, h_hat)
        axs[1,1].set_title("h_hat (correction coefficients)")
        axs[1,1].set_xlabel("Measurement index")
        axs[1,1].set_ylabel("value (h_hat)")
        axs[1,1].set_xticks([t if t > 0 else 1 for t in axs[1,1].get_xticks()])
        axs[1,1].set_xlim(right=len(h_hat)+1)

    print(f"||x_hat||_1 = {np.linalg.norm(x_hat, 1)}")
    print(f"||x_hat||_2 = {np.linalg.norm(x_hat)}")
    if x_true is not None:
        print(f"MAE(x_hat, x_true) = {np.linalg.norm(x_hat-x_true, 1)/x_hat.shape[0]}")
        print(f"RMSE(x_hat, x_true) = {np.linalg.norm(x_hat-x_true)/np.sqrt(x_hat.shape[0])}")
    print(f"MAE(y_predict, y_observed) = {np.linalg.norm(y_predict-y_observed, 1)/y_predict.shape[0]}")
    print(f"RMSE(y_predict, y_observed) = {np.linalg.norm(y_predict-y_observed)/np.sqrt(y_predict.shape[0])}")
    if h_hat is not None:
        print(f"Min h_hat = {np.min(h_hat)}")
        print(f"Max h_hat = {np.max(h_hat)}")

    return fig, axs


def plot_gcv(M: np.ndarray, y: np.ndarray,
            title_plot: str = "GCV function"
) -> tuple[Figure, Axes]:
    """
    Plot the GCV (Generalized Cross-Validation) curve for Tikhonov regularization
    parameter selection, marking the selected minimum.

    Call this explicitly with the same (M, y) (e.g. M_PAMILT, y)
    you'd pass to fit() if/when a plot is wanted.

    Parameters
    ----------
    M : np.array, (p,n)
        System matrix (e.g. M_PAMILT).
    y : np.array, (p,)
        Right-hand side (measurements).
    title_plot : string, optional
        Title of the plot (the selected minimum is appended automatically).
        The default is "GCV function".

    Returns
    -------
    fig : Figure
    ax : Axes
    """

    plt.rc("font", size=12)
    plt.rc("axes", titlesize=16)
    plt.rc("axes", labelsize=16)

    reg_param, G, reg_min = model_utils.recoverGCVLambdas(M, y)
    min_i = np.argmin(G)
    min_g = G[min_i]

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(reg_param, G, '-')
    ax.plot(reg_min, min_g, '*', color='red', markersize=10)
    # ax.plot([reg_min, reg_min], [min_g / 1000, min_g], ':', color='red')

    ax.set_xscale("log")
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel(r"$G(\lambda)$")
    ax.set_title(f"{title_plot}, minimum at " + r"$\lambda$" + f" = {reg_min:.4g}")

    print(f"Selected lambda (GCV grid minimum): {reg_min:.6g}")

    return fig, ax


def plot_bias_corrections(bias_corrections: tuple[np.ndarray, np.ndarray, np.ndarray],
                          bias_corrections_gt: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
                          range_interval: float | None = None) -> tuple[Figure, np.ndarray]:
    """
    Plot each bias correction coefficient vector (Hh, Hv, Ht).
    Optionally: compare with ground truth bias corrections.

    Parameters
    ----------
    bias_corrections : tuple of np.array (p,)
        Tuple of 3 bias correction coefficient vectors (Hh, Hv, Ht).
    bias_corrections_gt : tuple of np.array (p,), optional
        Ground truth bias corrections to plot for comparison if passed.
        The default is None.
    range_interval : double, optional
        If passed, y-axis is set to [-range_interval, +range_interval] on all subplots.
        The default is None (auto-scale).

    Returns
    -------
    fig : Figure
    axs : np.array of Axes
    """

    plt.rc("font", size=12)
    plt.rc("axes", titlesize=16)
    plt.rc("axes", labelsize=16)

    fig, axs = plt.subplots(1, 3, figsize=(20, 5), sharey=True)
    titles = ["Hh", "Hv", "Ht"]

    for i, (ax, title) in enumerate(zip(axs, titles)):
        h = bias_corrections[i]
        x_index = range(1, len(h)+1)

        ax.plot(x_index, h, color='blue', label="h_hat")

        if bias_corrections_gt is not None:
            h_gt = bias_corrections_gt[i]
            ax.plot(x_index, h_gt, color='orange', label="h_true", linestyle='dashed')

        ax.set_title(title)
        ax.set_xlabel("Source index")
        ax.set_ylabel("Correction value")
        ax.set_xticks([t if t > 0 else 1 for t in ax.get_xticks()])
        ax.set_xlim(right=len(h)+1)
        if range_interval is not None:
            ax.set_ylim(-range_interval, range_interval)

    return fig, axs


def plot_predicted_shifts(longitudes: np.ndarray,
                          latitudes: np.ndarray,
                          times: np.ndarray,
                          y_observed: np.ndarray,
                          tm_int: np.ndarray,
                          lon_min: float,
                          lon_max: float,
                          lat_min: float,
                          lat_max: float,
                          xstar: np.ndarray,
                          hs: tuple[np.ndarray, np.ndarray, np.ndarray],
                          ht: np.ndarray,
                          scale: float = 1.0
) -> tuple[Figure, Axes]:
    """
    Create a plot of predicted shifts over the domain of interest.

    Parameters
    ----------
    longitudes : np.array(p)
        longitudes of the measurements locations.
    latitudes : np.array(p)
        latitudes of the measurements locations.
    times : np.array(p, 2)
        time intervals of the measurements, first column is start, second end of the interval.
    y_observed : np.array(p,)
        observed values for the measurements.
    tm_int : np.array(2,)
        time interval of the prediction.
    lon_min : float
        smallest longitude of the domain.
    lon_max : float
        largest longitude of the domain.
    lat_min : float
        smallest latitude of the domain.
    lat_max : float
        largest latitude of the domain.
    xstar : np.array(n, 4)
        spatio-temporal coordinates of the grid.
    hs : tuple of np.array(n, 1)
        Predicted (horizontal, vertical, temporal) shifts for coordinates in xstar, in
        real scale -- e.g. the real_scale tuple returned by
        ElasticGPBilinearModel.predictBc(xstar). hs[0] is the horizontal shift,
        hs[1] the vertical shift, hs[2] the temporal shift.
    ht : np.array(p,)
        estimated time shift in the locations of stations 
        (ElasticGPBilinearModel.bias_corr[2]*ElasticGPBilinearModel.shvt[2]).
    scale : float
        scaling coefficient that scales the shifts to make them visible.

    Returns
    -------
    fig : Figure
    ax : Axes
    """

    if not _HAS_CARTOPY:
        raise ImportError(
            "plot_predicted_shifts() requires cartopy, which is not installed. "
            "Install it with `pip install cartopy` (or `conda install -c conda-forge cartopy`) "
            "to use this function."
        )

    projection = ccrs.PlateCarree()
    lon_span, lat_span = lon_max - lon_min, lat_max - lat_min
    fig, ax = plt.subplots(1,1, figsize=(10, 10 * lat_span / lon_span),
        subplot_kw={"projection": ccrs.PlateCarree()},)

    #indices of predictions of the desired timestep
    tmind = np.where((xstar[:, 2] == tm_int[0]) & (xstar[:, 3] == tm_int[1]))[0]

    #find the active stations
    alllonlats = np.stack((longitudes, latitudes), axis=1)
    valid_lonlats = alllonlats[(y_observed > 0) & (times[:, 0] == tm_int[0]) & (times[:, 1] == tm_int[1])]
    stations = np.unique(valid_lonlats, axis=0)
    tm_max = np.max([np.abs(hs[2]).max(), np.abs(ht).max()])

    #plot the shifts, modifies ax
    hs_array = np.stack(hs, axis=1)[:,:,0]
    hs_i = hs_array[tmind, :]*scale
    xcords = np.unique(xstar[:, 0])
    stepsize = xcords[1] - xcords[0]
    _map_plot(ax, hs_i, tm_max, lon_min, lon_max, lat_min, lat_max, xstar[tmind,0], xstar[tmind,1], stations, stepsize)

    #create the legend
    N = 256
    alphas = np.linspace(0.2, 1.0, N)
    blues = np.zeros((N, 4))
    blues[:, 1] = 6/255  # Green channel
    blues[:, 2] = 177/255  # Blue channel
    blues[:, 3] = alphas  # Alpha channel
    blue_cmap = ListedColormap(blues)

    greens = np.zeros((N, 4))
    greens[:, 1] = 105/255  # Green channel
    greens[:, 2] = 19/255  # Blue channel
    greens[:, 3] = alphas
    green_cmap = ListedColormap(greens)

    norm = Normalize(vmin=0, vmax=1)
    sm_blue = cm.ScalarMappable(norm=norm, cmap=blue_cmap)
    sm_green = cm.ScalarMappable(norm=norm, cmap=green_cmap)
    sm_blue.set_array([])
    sm_green.set_array([])

    cax_blue = fig.add_axes([0.3, 0.1, 0.15, 0.01])   # [x0, y0, width, height]
    cax_green = fig.add_axes([0.55, 0.1, 0.15, 0.01])

    cbar1 = fig.colorbar(sm_blue, cax = cax_blue, orientation='horizontal', label='Positive |time shift|')
    cbar2 = fig.colorbar(sm_green, cax = cax_green, orientation='horizontal', label='Negative |time shift|')

    cbar1.ax.xaxis.label.set_size(13) 
    cbar2.ax.xaxis.label.set_size(13)
    cbar1.ax.xaxis.label.set_size(12)
    cbar2.ax.xaxis.label.set_size(12)

    fig.subplots_adjust(bottom=0.2)

    return fig, ax


def _map_plot(ax: Axes,
              hs_i: np.ndarray,
              time_max: float,
              lon_min: float,
              lon_max: float,
              lat_min: float,
              lat_max: float,
              longitudes: np.ndarray,
              latitudes: np.ndarray,
              stations: np.ndarray,
              stepsize: float
) -> None:
    """
    Plots the shifts into provided Axes object.

    Parameters
    ----------
    ax : Axes
        the axes object where shifts should be plotted.
    hs_i : np.array
        array of predicted shifts for the selected time interval.
    time_max : float
        largest absolute shift in time axis.
    lon_min : float
        smallest longitude of the domain.
    lon_max : float
        largest longitude of the domain.
    lat_min : float
        smallest latitude of the domain.
    lat_max : float
        largest latitude of the domain.
    longitudes : np.array
        longitudes of the grid.
    latitudes : np.array
        latitudes of the grid.
    stations : np.array
        locations of the active stations, first column is longitude, second latitude.
    stepsize : float
        the spacing between grid points.
    """
    
    colors = []
    timeshifts = hs_i[:, 2]/time_max
    for val in timeshifts.flatten():
        # Blue for positive, green for negative
        if val >= 0:
            base_color = np.array([0, 6/255, 177/255])  # Blue RGB
        else:
            base_color = np.array([0, 105/255, 19/255])  # Green RGB

        # Alpha: stronger if further from zero
        alpha = np.min((0.2 + abs(val/5*4), 1.0))  # abs in [0, 1]

        rgba = np.concatenate([base_color, [alpha]])
        colors.append(rgba)

    colors = np.array(colors)

    # Add map features
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.5)
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.2)
    ax.set_extent([lon_min - stepsize, lon_max + stepsize,
                        lat_min - stepsize, lat_max + stepsize])
    ax.set_aspect('equal')
    # Set ticks
    ax.set_xticks(np.arange(lon_min, lon_max+1, 5), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(lat_min, lat_max+1, 5), crs=ccrs.PlateCarree())

    # Format ticks with degree symbols
    lon_formatter = cticker.LongitudeFormatter()
    lat_formatter = cticker.LatitudeFormatter()

    ax.xaxis.set_major_formatter(lon_formatter)
    ax.yaxis.set_major_formatter(lat_formatter)

    # Quivers
    quiv = ax.quiver(longitudes, latitudes, hs_i[:, 0], hs_i[:, 1], 
                angles='xy', scale_units='xy', scale=1, width=0.005, color=colors, transform=ccrs.PlateCarree())
    
    quiv.set_path_effects([pe.Stroke(linewidth=0.1, foreground='black'), pe.Normal()])
    
    ax.plot(stations[:, 0], stations[:, 1], 'o', color="black", linestyle="None", markersize=3, label="Station", transform=ccrs.PlateCarree())


def multi_L_curve(ls: np.ndarray,
                  ss: np.ndarray,
                  mses: np.ndarray,
                  mxhs: np.ndarray,
                  shvt: np.ndarray
) -> tuple[Figure, Axes]:
    """
    Creates multi-L-curve plot for a grid of lengthscale and outputscale values.
    Does not contain labels for the outputscale values, to avoid clutter.

    Parameters
    ----------
    ls : np.array(ls_size), 
        vector of lengthscales.
    ss : np.array(ss_size), 
        vector of outputscales.
    mses : np.array(ls_size, ss_size), 
        matrix of MSE values for the grid, lengthscale is fixed for rows, outputscale is fixed for columns, the order is the same as in ls and ss.
    mxhs : np.array(ls_size, ss_size), 
        matrix of maximal absolute shift values for the grid, lengthscale is fixed for rows, outputscale is fixed for columns, the order is the same as in ls and ss.
    shvt : np.array(3), 
        vector of scale factors for the shift values (s_h, s_v, s_t).
        
    Returns
    -------
    fig : Figure
    ax : Axes
    """

    #check if ls and ss are increasing
    if not np.all(np.diff(ls) > 0):
        order = np.argsort(ls)
        ls = ls[order]
        mses = mses[order, :]
        mxhs = mxhs[order, :]
    if not np.all(np.diff(ss) > 0):
        order = np.argsort(ss)
        ss = ss[order]
        mses = mses[:, order]
        mxhs = mxhs[:, order]

    fig, ax = plt.subplots(1,1,figsize=(12,5))
    for (iss, s) in enumerate(ss):
        line, = ax.plot(mses[:, iss], mxhs[:, iss], linestyle=':', alpha=0.4, linewidth=0.7, color = 'black')
       
    for (il, l) in enumerate(ls):
        line, = ax.plot(mses[il, :], mxhs[il,:], linestyle='--', alpha=0.5, linewidth=1.0)
        ax.plot(mses[il, :], mxhs[il,:], linestyle='None', marker='x', color=line.get_color(), alpha=1.0, label = f"l={l}°/{l*6:.2f}hr", markersize = 9)

    ax.set_ylabel("Maximal shift ", fontsize=15)
    ax.set_xlabel("MSE", fontsize=15)
    ax.legend(fontsize=14)
    ax.set_title("Multi-L-curve plot", fontsize=17)

    ax.axhline(y=1.0, color='black', linestyle='--', linewidth=0.5)

    ytick_positions = ax.get_yticks()
    ax.set_yticks(ytick_positions)

    custom_labels = [f"{y*shvt[0]:.1f}°/{y*shvt[1]:.1f}°/{y*shvt[2]:.0f}hr" for y in ytick_positions]
    ax.set_yticklabels(custom_labels)
    ax.tick_params(axis='both', labelsize=13)

    return fig, ax


def multi_L_curve_labeled(ls: np.ndarray,
                          ss: np.ndarray,
                          mses: np.ndarray,
                          mxhs: np.ndarray,
                          shvt: np.ndarray,
                          deg2hour_factor: float,
                          labeled_lengthscale: float | None = None
) -> tuple[Figure, Axes]:
    """
    Creates multi-L-curve plot for a grid of lengthscale and outputscale values.
    Outputscale values are labeled in a strip below the x-axis, with each value
    connected by a thin line to the corresponding point on the lowest-lengthscale curve.

    Parameters
    ----------
    ls : np.array(ls_size), 
        vector of lengthscales.
    ss : np.array(ss_size), 
        vector of outputscales.
    mses : np.array(ls_size, ss_size), 
        matrix of MSE values for the grid, lengthscale is fixed for rows, outputscale
        is fixed for columns, the order is the same as in ls and ss.
    mxhs : np.array(ls_size, ss_size),  
        matrix of maximal absolute shift values for the grid, lengthscale is fixed for rows,
        outputscale is fixed for columns, the order is the same as in ls and ss.
    shvt : np.array(3), 
        vector of scale factors for the shift values (s_h, s_v, s_t).
    deg2hour_factor : float, 
        factor to convert degrees to hours for length-scale values.
    labeled_lengthscale : float, optional
        lengthscale for which to label the outputscale values. 
        Default is None, which means the lowest lengthscale is used for labeling.

    Returns
    -------
    fig : Figure
    ax : Axes
    """

    # --- sort if needed ---
    if not np.all(np.diff(ls) > 0):
        order = np.argsort(ls)
        ls = ls[order]
        mses = mses[order, :]
        mxhs = mxhs[order, :]
    if not np.all(np.diff(ss) > 0):
        order = np.argsort(ss)
        ss = ss[order]
        mses = mses[:, order]
        mxhs = mxhs[:, order]

    if labeled_lengthscale is None:
        ll_ind = np.argmin(ls)
    else:
        if np.isin(labeled_lengthscale, ls):
            ll_ind = np.where(ls == labeled_lengthscale)[0][0]
        else:
            raise ValueError(f"labeled_lengthscale {labeled_lengthscale} is not in provided length-scale values!")


    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    fig.subplots_adjust(bottom=0.25)   # reserve room for the callout strip

    # --- per-lengthscale curves (colored, marker x) ---
    for il, l in enumerate(ls):
        line, = ax.plot(mses[il, :], mxhs[il, :],
                        linestyle='--', alpha=0.5, linewidth=1.0)
        ax.plot(mses[il, :], mxhs[il, :],
                linestyle='None', marker='x', color=line.get_color(),
                alpha=1.0, label=f"l={l}°/{l*deg2hour_factor:.2f}hr", markersize=9)
        if il == ll_ind:
            ls_col = line.get_color()

    line, = ax.plot(mses[ll_ind, :], mxhs[ll_ind, :],
                        linestyle='--', alpha=0.5, linewidth=1.0, color = ls_col)
    ax.plot(mses[ll_ind, :], mxhs[ll_ind, :],
            linestyle='None', marker='x', color=ls_col,
            alpha=1.0, label=f"l={ls[ll_ind]}°/{ls[ll_ind]*deg2hour_factor:.2f}hr", markersize=9)

    ax.set_ylabel("Maximal shift", fontsize=15)
    ax.set_xlabel("MSE", fontsize=15)
    ax.legend(fontsize=14, loc='upper right')   # away from the strip
    ax.set_title("Multi-L-curve plot", fontsize=17)
    ax.axhline(y=1.0, color='black', linestyle='--', linewidth=0.5)

    # --- custom y-tick labels (real-units triple) ---
    ytick_positions = ax.get_yticks()
    ax.set_yticks(ytick_positions)
    custom_labels = [f"{y*shvt[0]:.1f}°/{y*shvt[1]:.1f}°/{y*shvt[2]:.0f}hr"
                     for y in ytick_positions]
    ax.set_yticklabels(custom_labels)
    ax.tick_params(axis='both', labelsize=13)

    # --- outputscale callout strip (anchored to lowest-lengthscale curve = ls[0]) ---
    n_s = len(ss)+1
    y_text = -0.18    # vertical position of labels in axes fraction
    x_text = (0.5) / n_s
    ax.text(
        x_text, y_text, r"$\sigma:$", color = ls_col,
        transform=ax.transAxes, ha='center', va='center', fontsize=13,
    )

    for iss, s in enumerate(ss):
        x_pt = mses[ll_ind, iss]
        y_pt = mxhs[ll_ind, iss]
        x_text = (n_s - 0.5 - iss ) / n_s 
        ax.annotate(
            f"{s:.1e}",
            xy=(x_pt, y_pt), xycoords='data',
            xytext=(x_text, y_text), textcoords='axes fraction',
            ha='center', va='center', fontsize=10,
            arrowprops=dict(arrowstyle='-', color='gray', lw=0.5, linestyle=":"),
        )

    # box around the strip
    box = FancyBboxPatch(
        (0.0, y_text - 0.05), 1.0, 0.085,
        boxstyle='round,pad=0.005',
        transform=ax.transAxes,
        facecolor='white', edgecolor='gray', linewidth=0.6,
        clip_on=False, zorder=0,
    )
    ax.add_patch(box)

    return fig, ax
