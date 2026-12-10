#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETEX bias-correction run: ElasticBilinearModel wrapping LS-APC (l_0=-0.5).

Loads the ETEX1 data, builds the spatially-temporally limited index_L, fits the
model and saves the results to results/biasCorrLSAPC_res.npy.
"""

from pathlib import Path

import h5py
import pandas as pd
import numpy as np

from inversion_toolbox.general_utils.data_prep import scaleDataVB
from inversion_toolbox.models.vb_lin.lsapc import LSAPC
from inversion_toolbox.models.bias_corr.bayesian_bias_corr.elastic_bilinear_model import ElasticBilinearModel

# Paths anchored at the repository root (this file lives in <repo>/scripts/),
# so the script works from any working directory
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "ETEX1_hysplit_bilin_data"
RESULTS_DIR = REPO_ROOT / "results"

mat_file_path = DATA_DIR / "ETEX1_biasCorr_data.mat"
csv_station_list = DATA_DIR / "stationlist"
results_file = RESULTS_DIR / "biasCorrLSAPC_res.npy"


def main() -> None:
    """
    Load the ETEX1 data, fit ElasticBilinearModel(LSAPC) and save the results.
    """

    with h5py.File(mat_file_path, "r") as mat_file:
        M = mat_file['M'][:]
        Ms = mat_file['M_J_all'][:]
        Mn = mat_file['M_S_all'][:]

        Mw = mat_file['M_Z_all'][:]
        Me = mat_file['M_V_all'][:]

        Mtm = mat_file['M_tm1_all'][:]
        Mtp = mat_file['M_tp1_all'][:]
        # convert MatLab indices to Python indices
        ind0 = mat_file['ind0'][:]-1
        x_true = mat_file['x_true'][:]
        y = mat_file['y'][:]
        y_loaded = mat_file['y_loaded'][:]

    column_names = ["ID", "Location", "Lat", "Lon", "Number1", "Number2"]
    stations = pd.read_csv(csv_station_list, delimiter=",", header=None, names=column_names, usecols=range(6))
    lons = stations["Lon"].values.repeat(30)
    lats = stations["Lat"].values.repeat(30)
    # tile (not repeat): cycles 1..30 within each station's block of 30 rows,
    # matching lons/lats.repeat(30)'s station-major layout (each station occupies
    # 30 consecutive rows, one per time step).
    times = np.tile(np.arange(1,31,1), 168)

    # Spatial correction (centered-difference normalization: (f(x+h)-f(x-h))/2)
    Mh = 0.5*(Me[0,:,:].T - Mw[0,:,:].T)
    Mv = 0.5*(Ms[0,:,:].T - Mn[0,:,:].T)

    # Temporal correction (centered-difference normalization)
    Mt = 0.5*(Mtm.T - Mtp.T)

    # Alignment with rows having measurements
    M = M.T

    # Spatially-temporally limited index_L
    p, _ = M.shape
    index_L = np.zeros((p, p), dtype=int)
    for i in range(p):
        for j in range(p):
            if i > j:  # Only consider the lower triangular matrix
                # Calculate the distance between measuring stations
                distance = np.sqrt((lons[i] - lons[j])**2 + (lats[i] - lats[j])**2)
                if distance < 1.0:  # Check if distance is below the threshold
                    # Check if time activity windows overlap
                    if np.abs(times[i] - times[j]) < 2:
                        index_L[i, j] = 1

    #show where ls are zero and nonzero
    #Delete CEZ
    indRem = ind0.reshape(-1).astype(int)

    # Perform deletion of elements at indices indRem
    y = np.delete(y_loaded, indRem)  # Remove elements from `y` at indices `indRem`
    M = np.delete(M, indRem, axis=0)  # Remove rows from `M` at indices `indRem`
    Mh = np.delete(Mh, indRem, axis=0)
    Mv = np.delete(Mv, indRem, axis=0)
    Mt = np.delete(Mt, indRem, axis=0)
    x_true = x_true.reshape(-1)
    index_L = np.delete(index_L, indRem, axis=0)  # Remove rows from `index_L`
    index_L = np.delete(index_L, indRem, axis=1)  # Remove columns from `index_L`
    lons = np.delete(lons, indRem)  # Remove elements from `lons`
    lats = np.delete(lats, indRem)
    print("Data loaded")

    # scale data
    y_s, M_s, Mh_s, Mv_s, Mt_s = scaleDataVB(y, M, Mh, Mv, Mt)

    # Use model
    modelBayesianSmoothAndSparse = LSAPC(positivity=True, correct_positivity_sigma=True, iter_count=100, l_0=-1.0, 
                                    v_0=1e0, flag_check_convergence=False, show_progress=False)

    biasCorrectedLSAPC = ElasticBilinearModel(modelBayesianSmoothAndSparse, iter_count=500, 
                show_progress=True, reduced_iter_count_IM=50, generate_history=True, index_L=index_L, 
                range_interval_constant=1.1,
                kappa_h_0 = 1e-10, nu_h_0 = 1e-10, zeta_h_0 = 1e-2, eta_h_0 = 1e-2,
                kappa_v_0 = 1e-10, nu_v_0 = 1e-10, zeta_v_0 = 1e-2, eta_v_0 = 1e-2,
                kappa_t_0 = 1e-10, nu_t_0 = 1e-10, zeta_t_0 = 1e-2, eta_t_0 = 1e-2)
    biasCorrectedLSAPC.fit(y_s, M_s, Mh_s, Mv_s, Mt_s)
    mu_x, sigma_x, omega_hat, bias_corrections = biasCorrectedLSAPC.getFittedValues()

    # print results
    print("Fit done with omega:", omega_hat)

    # save results
    print("Saving results to", results_file)
    with open(results_file, "wb") as f:
        np.save(f, mu_x)
        np.save(f, sigma_x)
        np.save(f, biasCorrectedLSAPC.predict(M,Mh,Mv,Mt))
        np.save(f, bias_corrections[0])
        np.save(f, bias_corrections[1])
        np.save(f, bias_corrections[2])
        np.save(f, np.array(biasCorrectedLSAPC.getHistory()["omega_hat"]))


if __name__ == "__main__":
    main()
