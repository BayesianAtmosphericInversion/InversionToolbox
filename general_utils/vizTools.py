import math
import numpy as np
import matplotlib.pylab as plt

# TODO popisky os
# TODO možnost k log škále
# TODO indexace od 1 - TODO!!!

# TODO by-default historie zaplá -> TODO efektivně všechny podmodely!!!

def plot_minimalistic(x_hat, sigma_x_hat, omega_hat, title_plot="Estimate of x", x_true=None):
    """
    Plot x_hat with 1 std as estimated as diagonal of sigma_x_hat.
    Optionally: compare with x_true

    Parameters
    ----------
    x_hat : np.array (p,)
        Estimation of x.
    sigma_x_hat : np.array (p,pplot_extended
        Estimation of sigma_x to plot uncertainty.
    omega_hat : double
        Estimation of omega.
    title_plot : string, optional
        DESCRIPTION.
        The default is "".
    x_true : np.array (p,), optional
        x_true to plot for comparison with x_hat if passed.
        The default is None.
    """
    
    plt.rc("font", size=12)
    plt.rc("axes", titlesize=16)
    plt.rc("axes", labelsize=16)
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    
    
    ax.plot(x_hat,color = 'blue', label="x_hat")
    unc_1 = x_hat + np.sqrt(np.diag(sigma_x_hat))
    unc_2 = x_hat - np.sqrt(np.diag(sigma_x_hat))
    
    # ax.plot(unc_1,color = 'grey',linestyle='dashed')
    # ax.plot(unc_2,color = 'grey',linestyle='dashed')
    ax.fill_between(
        range(len(x_hat)),
        unc_2,
        unc_1,
        color='grey',
        alpha=0.3,
        label="1 std x_hat"
    )
    ax.set_title(title_plot)
    
    if x_true is not None:
        ax.plot(x_true, color = 'orange', label="x_true",linestyle='dashed')
    ax.legend()
    
    # TODO!!!
    # ax.set_xticks(range(len(x_hat), int(np.sqrt(len(x_hat)))), range(1, len(x_hat)+1, int(np.sqrt(len(x_hat)))))
    ax.set_xticks([t+1 for t in ax.get_xticks()])
    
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
        DESCRIPTION.
        The default is "".
    x_true : np.array (p,), optional
        x_true to plot for comparison with x_hat if passed.
        The default is None.
    """
    
    plt.rc("font", size=12)
    plt.rc("axes", titlesize=16)
    plt.rc("axes", labelsize=16)
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    
    axs[0].plot(x_hat,color = 'blue', label="x_hat")
    unc_1 = x_hat + np.sqrt(np.diag(sigma_x_hat))
    unc_2 = x_hat - np.sqrt(np.diag(sigma_x_hat))
    
    # axs[0].plot(unc_1,color = 'grey',linestyle='dashed')
    # axs[0].plot(unc_2,color = 'grey',linestyle='dashed')
    axs[0].fill_between(
        range(len(x_hat)),
        unc_2,
        unc_1,
        color='grey',
        alpha=0.3,
        label="1 std x_hat"
    )
    axs[0].set_title(title_plot)
    
    if x_true is not None:
        axs[0].plot(x_true, color = 'orange', label="x_true",linestyle='dashed')
    axs[0].legend()
    
    axs[1].plot(hist_omega)
    axs[1].set_title("omega_hat development")
    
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
                  data_fit_low_lim = 0.0, data_fit_high_lim = 1.1):
    plt.rc("font", size=12)
    plt.rc("axes", titlesize=16)
    plt.rc("axes", labelsize=16)
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    
    axs[0,0].plot(x_hat,color = 'blue', label="x_hat")
    unc_1 = x_hat + np.sqrt(np.diag(sigma_x_hat))
    unc_2 = x_hat - np.sqrt(np.diag(sigma_x_hat))
    
    # axs[0,0].plot(unc_1,color = 'grey',linestyle='dashed')
    # axs[0,0].plot(unc_2,color = 'grey',linestyle='dashed')
    axs[0,0].fill_between(
        range(len(x_hat)),
        unc_2,
        unc_1,
        color='grey',
        alpha=0.3,
        label="1 std x_hat"
    )
    axs[0,0].set_title(title_plot)
    
    if x_true is not None:
        axs[0,0].plot(x_true, color = 'orange', label="x_true",linestyle='dashed')
    axs[0,0].legend()
    
    axs[0,1].plot(hist_omega)
    axs[0,1].set_title("omega_hat development")
    
    
    axs[1,0].scatter(y_observed, y_predict, label="data fit")
    axs[1,0].set_xlim(data_fit_low_lim,data_fit_high_lim)
    axs[1,0].set_ylim(data_fit_low_lim,data_fit_high_lim)
    
    lims = [
        np.min([axs[1,0].get_xlim(), axs[1,0].get_ylim()]),  # min of both axes
        np.max([axs[1,0].get_xlim(), axs[1,0].get_ylim()]),  # max of both axes
    ]
    axs[1,0].plot(lims, lims, color="green", linestyle="dashed", label="perfect fit")
    axs[1,0].legend()
    
    axs[1,0].set_title("Data fit - scatter plot")
    
    if V_hat is None:
        fig.delaxes(axs[1,1])
    else:
        axs[1,1].plot(np.diag(V_hat))
        axs[1,1].set_title("diag(V_hat)")
    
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
