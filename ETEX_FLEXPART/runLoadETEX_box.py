#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

import numpy as np

# general_utils lives one level up (the InversionToolbox root), which is not on
# sys.path when this script is run from inside ETEX_FLEXPART.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from general_utils.loadFlexpart import load_flexpart_source_receptor

if __name__ == "__main__":
    flexpart_output_dir = "/home/ulias-mic/utia/workspace/ETEX_box/ETEXI/OUT"
    measurement_csv_path = "/home/ulias-mic/utia/workspace/ETEX_box/ETEXI/data/etex1_data.csv"
    results_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ETEX_box_My.npz")

    # ETEX1 release site (Monterfil, France), snapped to the nearest FLEXPART grid cell.
    # Matches source_lon/source_lat used in etex_data_zpracovani.m.
    source_lon = -2.01
    source_lat = 48.06

    y, M = load_flexpart_source_receptor(
        flexpart_output_dir,
        measurement_csv_path,
        source_lon,
        source_lat,
    )
    print("Loaded y with shape", y.shape, "and M with shape", M.shape)

    print("Saving y and M to", results_file)
    np.savez(results_file, y=y, M=M)
