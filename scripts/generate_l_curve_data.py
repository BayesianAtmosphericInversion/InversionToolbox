#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regenerate results/fresh_l_curve_data.h5 for walkthroughs/04a-walkthrough_ETEX_bilinear.ipynb.

The original file (a grid search over the GP length-scale / output-scale of ElasticGPBilinearModel for the
multi-L-curve plot) got lost. This script refits the model over the same (lengthscale, outputscale) grid,
inferred from the notebook's plot, with the data loading/scaling and inner-model setup of the notebook's main fit cell.
"""

import os
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from inversion_toolbox.general_utils.data_prep import scaleDataVB
from inversion_toolbox.models.vb_lin.lsapc import LSAPC
from inversion_toolbox.models.bias_corr.bayesian_bias_corr.elastic_gp_bilinear_model import ElasticGPBilinearModel


# Paths anchored at the repository root (this file lives in <repo>/scripts/),
# so the script works from any working directory
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "ETEX1_hysplit_bilin_data"
RESULTS_DIR = REPO_ROOT / "results"

OUTPUT_PATH = RESULTS_DIR / "fresh_l_curve_data.h5"

# Grid inferred from the legend / sigma-strip of the multi-L-curve plot
LENGTHSCALES = np.array([0.01, 0.05, 0.09, 0.1, 0.2, 0.3, 0.5, 1.0, 5.0, 10.0])
OUTPUTSCALES = np.array([0.005, 0.007, 0.009, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.2, 0.3, 0.4, 0.5])

# shvt / deg2hour_factor as used by viz_tools.multi_L_curve_labeled in the notebook:
# spatial grid step 0.5deg, temporal grid step 3hr -> 1deg of lengthscale is "worth" 6hr
SHVT = np.array([0.5, 0.5, 3.0])
DEG2HOUR_FACTOR = 6.0

ITER_COUNT = 100
CONVERGENCE_LIMIT_ITER = 20
INNER_ITER_COUNT = 52


def loadEtexData() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load and pre-process the ETEX1 bias-correction dataset exactly as done in
    walkthroughs/04a-walkthrough_ETEX_bilinear.ipynb (data loading + scaling cells).

    Returns
    -------
    y : np.array, (p,)
    M, Mh, Mv, Mt : np.array, (p, n)
        Scaled measurement vector and SRS matrices.
    coords : np.array, (p, 4)
        Measurement coordinates (lon, lat, time start, time end).
    """

    with h5py.File(DATA_DIR / "ETEX1_biasCorr_data.mat", "r") as mat_file:
        M = mat_file['M'][:]
        Ms = mat_file['M_J_all'][:]
        Mn = mat_file['M_S_all'][:]
        Mw = mat_file['M_Z_all'][:]
        Me = mat_file['M_V_all'][:]
        Mtm = mat_file['M_tm1_all'][:]
        Mtp = mat_file['M_tp1_all'][:]
        ind0 = mat_file['ind0'][:] - 1
        y_loaded = mat_file['y_loaded'][:]

    column_names = ["ID", "Location", "Lat", "Lon", "Number1", "Number2"]
    stations = pd.read_csv(DATA_DIR / "stationlist", delimiter=",", header=None,
                            names=column_names, usecols=range(6))
    lons = stations["Lon"].values.repeat(30)
    lats = stations["Lat"].values.repeat(30)
    
    # 1 timestep corresponds to three hours
    times = np.tile(np.arange(1, 31, 1), 168)
    coords = np.stack([lons, lats, times - 1, times]).T

    # Spatial correction (centered-difference normalization)
    Mh = 0.5 * (Me[0, :, :].T - Mw[0, :, :].T)
    Mv = 0.5 * (Ms[0, :, :].T - Mn[0, :, :].T)
    # Temporal correction (centered-difference normalization)
    Mt = 0.5 * (Mtm.T - Mtp.T)

    M = M.T

    indRem = ind0.reshape(-1).astype(int)
    y = np.delete(y_loaded, indRem)
    M = np.delete(M, indRem, axis=0)
    Mh = np.delete(Mh, indRem, axis=0)
    Mv = np.delete(Mv, indRem, axis=0)
    Mt = np.delete(Mt, indRem, axis=0)
    coords = np.delete(coords, indRem, axis=0)

    y, M, Mh, Mv, Mt = scaleDataVB(y, M, Mh, Mv, Mt)

    return y, M, Mh, Mv, Mt, coords


def fitOnePoint(y: np.ndarray, M: np.ndarray, Mh: np.ndarray, Mv: np.ndarray, Mt: np.ndarray,
               coords: np.ndarray, l: float, s: float) -> tuple[float, float]:
    """
    Fit ElasticGPBilinearModel for one (lengthscale, outputscale) grid point.

    The lengthscale/outputscale are shared across the h/v/t axes. l_t must be
    passed in the same units as the raw time coordinate (time-step index, see
    loadEtexData), not hours -- so the spatial l (degrees) is converted via
    DEG2HOUR_FACTOR to an hour-equivalent (same number of grid steps in time
    as in space) and then divided by SHVT[2] (hours/step) to get back to
    step-index units. E.g. l=1.0 gives l_t=2.0, matching the walkthrough
    notebook's hand-picked l_h=l_v=1.0, l_t=2.0.

    Parameters
    ----------
    y, M, Mh, Mv, Mt : np.ndarray
        Scaled measurement vector and SRS matrices, as returned by loadEtexData.
    coords : np.array, (p, 4)
        Measurement coordinates.
    l : float
        Shared spatial length-scale (degrees) for this grid point.
    s : float
        Shared output-scale for this grid point.

    Returns
    -------
    mse, max_shift : float
        Final entries of model.history["MSE"] / ["max_normalized_h"].
    """

    model_inner = LSAPC(iter_count=INNER_ITER_COUNT, generate_history=True, positivity=True,
                        l_0=-1.0, flag_check_convergence=False, show_progress=False)
    model = ElasticGPBilinearModel(model_inner, l_h=l, l_v=l, l_t=l * DEG2HOUR_FACTOR / 3,
                                   sig_h=s, sig_v=s, sig_t=s,
                                   iter_count=ITER_COUNT, generate_history=True,
                                   reduced_iter_count_IM=1, show_progress=False,
                                   flag_check_convergence=True,
                                   convergence_limit_iter=CONVERGENCE_LIMIT_ITER)
    # l_t is divided by 3, because one step in time coordinates corresponds to 3 hours
    model.fit(y, M, Mh, Mv, Mt, train_coordinates=coords, shvt=SHVT)

    return model.history["MSE"][-1], model.history["max_normalized_h"][-1]


def openCheckpoint() -> h5py.File:
    """
    Open (or create) the output .h5 file with mse/max_shift datasets
    pre-filled with NaN, so already-computed grid points can be detected
    and skipped on resume.

    Returns
    -------
    f : h5py.File
        Open file handle (caller is responsible for closing it).
    """

    n_l, n_s = len(LENGTHSCALES), len(OUTPUTSCALES)

    is_new = not os.path.exists(OUTPUT_PATH)
    f = h5py.File(OUTPUT_PATH, "a")

    if is_new:
        f.create_dataset("lengthscales", data=LENGTHSCALES)
        f.create_dataset("outputscales", data=OUTPUTSCALES)
        f.create_dataset("mse", data=np.full((n_l, n_s), np.nan))
        f.create_dataset("max_shift", data=np.full((n_l, n_s), np.nan))
    elif not (np.array_equal(f["lengthscales"][:], LENGTHSCALES)
              and np.array_equal(f["outputscales"][:], OUTPUTSCALES)):
        f.close()
        raise ValueError(
            f"{OUTPUT_PATH} already exists but its grid does not match "
            "LENGTHSCALES/OUTPUTSCALES in this script. Delete/rename it "
            "to start a fresh grid, or fix the constants to resume."
        )

    return f


def main() -> None:
    """
    Run (or resume) the GP L-curve grid search and store each point in the checkpoint file.
    """

    y, M, Mh, Mv, Mt, coords = loadEtexData()

    f = openCheckpoint()
    mses = f["mse"]
    max_shifts = f["max_shift"]

    n_l, n_s = len(LENGTHSCALES), len(OUTPUTSCALES)
    total = n_l * n_s
    n_done = int(np.sum(~np.isnan(mses[:])))
    print(f"Resuming: {n_done}/{total} grid points already computed." if n_done
          else f"Starting fresh grid search over {total} points.")

    for il, l in enumerate(LENGTHSCALES):
        for iss, s in enumerate(OUTPUTSCALES):
            if not np.isnan(mses[il, iss]):
                continue

            n_done += 1
            l_t = l * DEG2HOUR_FACTOR / SHVT[2]
            print(f"[{n_done}/{total}] l_h=l_v={l:g} deg, l_t={l_t:g} (steps) / {l_t * SHVT[2]:g} hr, "
                  f"sigma={s:g}", flush=True)
            t0 = time.time()

            mse, max_shift = fitOnePoint(y, M, Mh, Mv, Mt, coords, l, s)

            mses[il, iss] = mse
            max_shifts[il, iss] = max_shift
            f.flush()

            print(f"    -> MSE={mse:.4g}, max_shift={max_shift:.4g}, {time.time() - t0:.1f}s", flush=True)

    f.close()
    print(f"Done. Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
