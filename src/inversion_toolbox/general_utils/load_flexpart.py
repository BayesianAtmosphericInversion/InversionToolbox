"""
Loading of structured FLEXPART backward-run output as measurements y and SRS matrix M.
"""

import glob
import os
from datetime import datetime

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

# Nanograms per 1 unit, for output_units's mass part.
_MASS_UNIT_TO_NG = {"ng": 1.0, "ug": 1e3, "mg": 1e6, "g": 1e9, "kg": 1e12}
_FLUX_DENSITY_SUFFIX = "/m2/s"


def loadFlexpartSRS(
    flexpart_output_dir: str,
    measurement_csv_path: str,
    source_lon: float,
    source_lat: float,
    height_level_index: int = 0,
    species_index: int = 1,
    age_class_index: int = 0,
    nc_filename_pattern: str = "grid_time_*.nc",
    measurement_column: str = "conc",
    min_valid_value: float = 0.0,
    csv_year: int | None = None,
    coord_tolerance_deg: float = 1e-3,
    time_tolerance_s: float = 1.0,
    output_units: str = "ng",
    earth_radius_m: float = 6371000.0,
    show_progress: bool = True,
    progress_chunk_size: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load a measurement vector y and source-receptor sensitivity matrix M (y ~ M @ x)
    for one fixed, known source location.

    Expects a FLEXPART backward-run grid_time output containing:

    - `longitude`, `latitude`, `height`: the output grid,
    - `spec{species_index:03d}_mr`: sensitivity field (age class, pointspec, time, height,
      latitude, longitude); each pointspec is one receptor (station + sampling window),
    - `RELSTART`, `RELEND`, `RELLNG1`, `RELLAT1`: release window and coordinates per pointspec,
    - attributes `iedate`, `ietime` (simulation end), `dxout`, `dyout` (grid resolution,
      degrees) and `loutstep` (output time step, seconds).

    The measurement CSV has one row per pointspec, in the FLEXPART release order, with
    columns `Start_m`/`Start_d`/`Start_h`, `End_m`/`End_d`/`End_h`, `Longitude`, `Latitude`
    and `measurement_column`.

    Note: reading a large file is slow (minutes, progress shown by a tqdm bar); save the
    result rather than re-calling this on every run.

    Parameters
    ----------
    flexpart_output_dir : str
        Directory containing the FLEXPART grid_time_*.nc output.
    measurement_csv_path : str
        Path to the measurement CSV described above.
    source_lon : float
        Longitude of the known, fixed source. Snapped to the nearest grid cell.
    source_lat : float
        Latitude of the known, fixed source. Snapped to the nearest grid cell.
    height_level_index : int, optional
        0-based index into the file's `height` levels to read.
        The default is 0 (typically the ground-level).
    species_index : int, optional
        1-based species number identifying which `spec{species_index:03d}_mr` field to
        read. The default is 1.
    age_class_index : int, optional
        0-based index into the (usually size-1) nageclass dimension.
        The default is 0.
    nc_filename_pattern : str, optional
        Glob pattern used to locate the grid_time file inside `flexpart_output_dir`.
        Must match exactly one file.
        The default is "grid_time_*.nc".
    measurement_column : str, optional
        Column of the measurement CSV to use as y.
        The default is "conc".
    min_valid_value : float, optional
        Rows with `measurement_column` below this value are dropped from both y and M
        (i.e. un-sampled/invalid measurements).
        The default is 0.0.
    csv_year : int, optional
        Calendar year to assume for the CSV's month/day/hour columns. If None, taken from
        the FLEXPART file's simulation end date.
        The default is None.
    coord_tolerance_deg : float, optional
        Maximum allowed difference (degrees) between the CSV's Longitude/Latitude and
        the FLEXPART file's own release coordinates, used to confirm the CSV rows are
        correctly aligned with the release points.
        The default is 1e-3.
    time_tolerance_s : float, optional
        Maximum allowed difference (seconds) between the CSV's sampling window and the
        FLEXPART file's own release window, used for the same alignment check.
        The default is 1.0.
    output_units : str, optional
        Unit convention for x in y = M @ x. One of "ng", "ug", "mg", "g", "kg" for a
        total mass emitted per time bin, or the same mass unit suffixed with "/m2/s"
        (e.g. "kg/m2/s", "g/m2/s") for a per-area, per-second emission flux density
        instead of a per-bin total. The default is "ng" (total mass per time bin, in
        nanograms), matching this toolbox's existing x_true convention.
    earth_radius_m : float, optional
        Earth radius (m) used to compute the source cell's area for the per-time-bin
        (non flux-density) unit options.
        The default is 6371000.0.
    show_progress : bool, optional
        Whether or not to display a tqdm progress bar while reading the sensitivity
        field (the slowest step). The default is True.
    progress_chunk_size : int, optional
        Number of pointspec entries read per progress-bar step.
        Each step of progress bar represents a chunk of size progress_chunk_size.
        The default is 100.

    Raises
    ------
    FileNotFoundError
        If `flexpart_output_dir` is not an existing directory, or `measurement_csv_path`
        is not an existing file.
    PermissionError
        If there is no read permission on `flexpart_output_dir`, on the measurement CSV
        or on the FLEXPART grid_time file.
    ValueError
        If `flexpart_output_dir` does not contain exactly one file matching
        `nc_filename_pattern`; if `output_units` is not a recognized unit; if the
        measurement CSV's row count does not match the number of pointspec release
        points; or if any row's coordinates/sampling window disagree with the
        corresponding release point beyond the given tolerances (indicating the CSV is
        not aligned with the FLEXPART release order).

    Returns
    -------
    y : np.ndarray, (n_valid,)
        Measurement vector, filtered to valid entries.
    M : np.ndarray, (n_valid, n_time_bins)
        Sensitivity of each valid receptor to the fixed source's emission during each
        forward-ordered source-time bin (bin 0 = earliest), in the unit convention
        chosen via `output_units`.
    """

    # Check all input files first
    if not os.path.isdir(flexpart_output_dir):
        raise FileNotFoundError(
            f"FLEXPART output directory '{flexpart_output_dir}' does not exist or is not a directory."
        )
    if not os.access(flexpart_output_dir, os.R_OK):
        raise PermissionError(f"No read permission on FLEXPART output directory '{flexpart_output_dir}'.")
    if not os.path.isfile(measurement_csv_path):
        raise FileNotFoundError(f"Measurement CSV '{measurement_csv_path}' does not exist or is not a file.")
    if not os.access(measurement_csv_path, os.R_OK):
        raise PermissionError(f"No read permission on measurement CSV '{measurement_csv_path}'.")

    nc_candidates = sorted(glob.glob(os.path.join(flexpart_output_dir, nc_filename_pattern)))
    if len(nc_candidates) != 1:
        raise ValueError(
            f"Expected exactly one file matching '{nc_filename_pattern}' in "
            f"'{flexpart_output_dir}', found {len(nc_candidates)}."
        )
    if not os.access(nc_candidates[0], os.R_OK):
        raise PermissionError(f"No read permission on FLEXPART output file '{nc_candidates[0]}'.")

    is_flux_density = output_units.endswith(_FLUX_DENSITY_SUFFIX)
    mass_unit = output_units[: -len(_FLUX_DENSITY_SUFFIX)] if is_flux_density else output_units
    if mass_unit not in _MASS_UNIT_TO_NG:
        raise ValueError(
            f"Unknown output_units '{output_units}'; expected one of "
            f"{sorted(_MASS_UNIT_TO_NG)}, optionally suffixed with '{_FLUX_DENSITY_SUFFIX}'."
        )
    ng_per_unit = _MASS_UNIT_TO_NG[mass_unit]

    with h5py.File(nc_candidates[0], "r") as nc_file:
        longitude = nc_file["longitude"][:]
        latitude = nc_file["latitude"][:]
        height = nc_file["height"][:]

        lon_idx = int(np.argmin(np.abs(longitude - source_lon)))
        lat_idx = int(np.argmin(np.abs(latitude - source_lat)))

        # A layer's lower bound is the previous layer's upper bound (0 for the first
        # layer); dividing by this thickness turns the file's layer-integrated
        # sensitivity into a per-metre value, matching etex_data_zpracovani.m's /100.
        layer_lower = height[height_level_index - 1] if height_level_index > 0 else 0.0
        layer_thickness = float(height[height_level_index] - layer_lower)

        # netCDF4-over-HDF5 stores dimensions in the reverse of the order ncinfo/ncread
        # (MATLAB) report: this dataset's actual on-disk shape is
        # (nageclass, pointspec, time, height, latitude, longitude).
        variable = nc_file[f"spec{species_index:03d}_mr"]
        n_pointspec = variable.shape[1]
        n_time = variable.shape[2]

        # Read in chunks along the pointspec axis purely to make progress visible.
        # Chunking does not change the result.
        backward_time = np.empty((n_pointspec, n_time), dtype=variable.dtype)
        chunk_starts = range(0, n_pointspec, progress_chunk_size)
        for start in tqdm(chunk_starts, disable=not show_progress, desc="Reading FLEXPART sensitivity field"):
            end = min(start + progress_chunk_size, n_pointspec)
            backward_time[start:end] = variable[age_class_index, start:end, :, height_level_index, lat_idx, lon_idx]

        if not is_flux_density:
            # Grid-cell area on a sphere: R^2 * dlon[rad] * (sin(lat_upper) - sin(lat_lower)),
            # for the actual (snapped) source cell rather than the raw source_lat, since
            # that cell is what backward_time's sensitivity was computed for.
            dlon_deg = float(nc_file.attrs["dxout"][0])
            dlat_deg = float(nc_file.attrs["dyout"][0])
            loutstep_s = abs(float(nc_file.attrs["loutstep"][0]))
            cell_lat = float(latitude[lat_idx])
            lat_lower = np.deg2rad(cell_lat - dlat_deg / 2)
            lat_upper = np.deg2rad(cell_lat + dlat_deg / 2)
            cell_area_m2 = earth_radius_m**2 * np.deg2rad(dlon_deg) * (np.sin(lat_upper) - np.sin(lat_lower))

        rel_start = nc_file["RELSTART"][:]
        rel_end = nc_file["RELEND"][:]
        rel_lon = nc_file["RELLNG1"][:]
        rel_lat = nc_file["RELLAT1"][:]

        # RELSTART/RELEND's own long_name says "relative to simulation start", but they
        # are actually relative to simulation END (iedate/ietime) -- confirmed against
        # the measurement CSV's calendar timestamps, which only line up against iedate.
        sim_end = datetime.strptime(
            nc_file.attrs["iedate"].decode() + nc_file.attrs["ietime"].decode(), "%Y%m%d%H%M%S"
        )

    # Backward run: index t of the time axis holds the sensitivity t steps before each
    # receptor's own sampling window, so flipping it gives forward source-time order
    # (bin 0 = earliest), matching x_hat's convention elsewhere in this toolbox. Dividing
    # by layer_thickness gives a per-metre value in the (implicit) native unit of ng
    # per m^2 per second.
    M = np.flip(backward_time, axis=1) / layer_thickness

    if not is_flux_density:
        # Turns x from a flux density (mass/area/time) into a total mass per time bin:
        # dividing by the cell area removes the per-area normalization, and dividing by
        # the output time-step length removes the per-second normalization.
        M = M / (cell_area_m2 * loutstep_s)

    # Rescale from the native ng-based convention to the requested mass unit: a larger
    # mass unit (e.g. kg) means x is a smaller number for the same physical mass, so M
    # must grow by the same factor to keep y = M @ x unchanged.
    M = M * ng_per_unit

    measurements = pd.read_csv(measurement_csv_path)
    measurements.columns = [c.strip() for c in measurements.columns]

    if len(measurements) != n_pointspec:
        raise ValueError(
            f"Measurement CSV has {len(measurements)} rows but the FLEXPART output has "
            f"{n_pointspec} release points; rows must be in 1-to-1 order with release "
            "points to align y with M."
        )

    year = csv_year if csv_year is not None else sim_end.year
    start_seconds = np.array([
        (datetime(year, int(row.Start_m), int(row.Start_d), int(row.Start_h)) - sim_end).total_seconds()
        for row in measurements.itertuples()
    ])
    end_seconds = np.array([
        (datetime(year, int(row.End_m), int(row.End_d), int(row.End_h)) - sim_end).total_seconds()
        for row in measurements.itertuples()
    ])

    time_mismatch = np.where(
        (np.abs(start_seconds - rel_start) > time_tolerance_s)
        | (np.abs(end_seconds - rel_end) > time_tolerance_s)
    )[0]
    coord_mismatch = np.where(
        (np.abs(measurements["Longitude"].to_numpy() - rel_lon) > coord_tolerance_deg)
        | (np.abs(measurements["Latitude"].to_numpy() - rel_lat) > coord_tolerance_deg)
    )[0]
    if len(time_mismatch) > 0 or len(coord_mismatch) > 0:
        raise ValueError(
            "Measurement CSV rows are not aligned with the FLEXPART release points (row "
            f"order must match): time mismatches at rows {time_mismatch[:5].tolist()}, "
            f"coordinate mismatches at rows {coord_mismatch[:5].tolist()}."
        )

    valid = measurements[measurement_column].to_numpy() >= min_valid_value
    y = measurements[measurement_column].to_numpy()[valid]
    M = M[valid, :]

    return y, M
