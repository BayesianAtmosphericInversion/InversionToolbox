import math
import numpy as np
import matplotlib.pylab as plt


def plot_minimalistic(x_hat, sigma_x_hat, omega_hat, title_plot="Estimate of x", x_true=None):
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
    
    plt.show()


def plot_basic(x_hat, sigma_x_hat, omega_hat, hist_omega, title_plot="Estimate of x", x_true=None):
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
    
    plt.show()


def plot_extended(x_hat, sigma_x_hat, omega_hat, hist_omega,
                  V_hat, y_observed, y_predict,
                  title_plot="Estimate of x", x_true=None,
                  data_fit_low_lim = 0.0, data_fit_high_lim = 1.1,
                  log_scale: bool = False, min_value = None):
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
        The default is 0.0. Must be positive when log_scale=True.
    data_fit_high_lim : double, optional
        Upper axis limit for the data fit scatter plot.
        The default is 1.1.
    log_scale : bool, optional
        If True, both axes of the data fit scatter plot use log scale.
        The default is False.
    min_value : double, optional
        If not None, drops all y-values lower than this value for data fit scatter plot.
        The default is None.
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
    if min_value:
        y_plot_obs = y_observed[y_observed > min_value]
        y_plot_predict = y_predict[y_observed > min_value]
    else:
        y_plot_obs = y_observed
        y_plot_predict = y_predict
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
    
    plt.show()


def plot_bias_corrections(bias_corrections, bias_corrections_gt=None, range_interval=None):
    """
    Plot diagonal of each bias correction matrix (Hh, Hv, Ht).
    Optionally: compare with ground truth bias corrections.

    Parameters
    ----------
    bias_corrections : tuple of np.array (p,p)
        Tuple of 3 diagonal bias correction matrices (Hh, Hv, Ht).
    bias_corrections_gt : tuple of np.array (p,p), optional
        Ground truth bias corrections to plot for comparison if passed.
        The default is None.
    range_interval : double, optional
        If passed, y-axis is set to [-range_interval, +range_interval] on all subplots.
        The default is None (auto-scale).
    """

    plt.rc("font", size=12)
    plt.rc("axes", titlesize=16)
    plt.rc("axes", labelsize=16)

    _, axs = plt.subplots(1, 3, figsize=(20, 5), sharey=True)
    titles = ["Hh", "Hv", "Ht"]

    for i, (ax, title) in enumerate(zip(axs, titles)):
        h = np.diag(bias_corrections[i])
        x_index = range(1, len(h)+1)

        ax.plot(x_index, h, color='blue', label="h_hat")

        if bias_corrections_gt is not None:
            h_gt = np.diag(bias_corrections_gt[i])
            ax.plot(x_index, h_gt, color='orange', label="h_true", linestyle='dashed')

        ax.set_title(title)
        ax.set_xlabel("Source index")
        ax.set_ylabel("Correction value")
        ax.set_xticks([t if t > 0 else 1 for t in ax.get_xticks()])
        ax.set_xlim(right=len(h)+1)
        if range_interval is not None:
            ax.set_ylim(-range_interval, range_interval)
        ax.legend()

    plt.show()
