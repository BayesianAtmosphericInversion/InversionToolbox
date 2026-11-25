"""
Loading y and M from FLEXPART backward-run output (general_utils/load_flexpart.py).

A tiny synthetic grid_time file (written with h5py) and its matching measurement
CSV are built per test, so the expected M can be computed by hand.
"""

from datetime import datetime

import h5py
import numpy as np
import pandas as pd
import pytest

from inversion_toolbox.general_utils.load_flexpart import loadFlexpartSRS


LONGITUDE = np.array([10.0, 11.0, 12.0, 13.0])
LATITUDE = np.array([45.0, 46.0, 47.0])
HEIGHT = np.array([100.0, 500.0])
N_POINTSPEC, N_TIME = 3, 4
SIM_END = datetime(1994, 10, 26, 12)
LOUTSTEP_S = 3600.0

# the source is snapped to the nearest grid cell: longitude 11, latitude 46
SOURCE_LON, SOURCE_LAT = 11.2, 46.4
SOURCE_LON_IDX, SOURCE_LAT_IDX = 1, 1

START_HOURS = [0, 3, 6]          # sampling windows on 25 Oct, 3 h each
RECEPTOR_LON = [5.1, 6.2, 7.3]
RECEPTOR_LAT = [50.0, 51.0, 52.0]
CONCENTRATION = [1.0, -1.0, 2.0]  # the negative row is an invalid (un-sampled) measurement


def write_netcdf(path, sensitivity):
    """Write a minimal FLEXPART grid_time file holding the given sensitivity field."""
    rel_start = [(datetime(1994, 10, 25, h) - SIM_END).total_seconds() for h in START_HOURS]
    rel_end = [(datetime(1994, 10, 25, h + 3) - SIM_END).total_seconds() for h in START_HOURS]
    with h5py.File(path, "w") as f:
        f["longitude"] = LONGITUDE
        f["latitude"] = LATITUDE
        f["height"] = HEIGHT
        f["spec001_mr"] = sensitivity
        f["RELSTART"] = np.array(rel_start)
        f["RELEND"] = np.array(rel_end)
        f["RELLNG1"] = np.array(RECEPTOR_LON)
        f["RELLAT1"] = np.array(RECEPTOR_LAT)
        f.attrs["iedate"] = np.bytes_(SIM_END.strftime("%Y%m%d"))
        f.attrs["ietime"] = np.bytes_(SIM_END.strftime("%H%M%S"))
        f.attrs["dxout"] = np.array([1.0])
        f.attrs["dyout"] = np.array([1.0])
        f.attrs["loutstep"] = np.array([-LOUTSTEP_S])   # backward run: negative step


def measurement_table():
    """Measurement CSV contents matching the synthetic FLEXPART file."""
    return pd.DataFrame({
        "Start_m": [10] * N_POINTSPEC, "Start_d": [25] * N_POINTSPEC, "Start_h": START_HOURS,
        "End_m": [10] * N_POINTSPEC, "End_d": [25] * N_POINTSPEC, "End_h": [h + 3 for h in START_HOURS],
        "Longitude": RECEPTOR_LON, "Latitude": RECEPTOR_LAT, "conc": CONCENTRATION,
    })


@pytest.fixture(name="flexpart")
def fixture_flexpart(tmp_path):
    """Writes the FLEXPART file and CSV; returns (output_dir, csv_path, sensitivity field)."""
    sensitivity = np.random.default_rng(0).random((1, N_POINTSPEC, N_TIME, len(HEIGHT), len(LATITUDE), len(LONGITUDE)))
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    write_netcdf(output_dir / "grid_time_19941026120000.nc", sensitivity)
    csv_path = tmp_path / "measurements.csv"
    measurement_table().to_csv(csv_path, index=False)
    return output_dir, csv_path, sensitivity


def load(flexpart, **kw):
    """Call loadFlexpartSRS on the fixture's files."""
    output_dir, csv_path, _ = flexpart
    return loadFlexpartSRS(str(output_dir), str(csv_path), SOURCE_LON, SOURCE_LAT, show_progress=False, **kw)


def source_cell_area_m2(earth_radius_m=6371000.0):
    """Area of the 1 x 1 degree source grid cell in m^2."""
    lat = np.deg2rad(LATITUDE[SOURCE_LAT_IDX])
    half = np.deg2rad(0.5)
    return earth_radius_m ** 2 * np.deg2rad(1.0) * (np.sin(lat + half) - np.sin(lat - half))


def expected_native_M(sensitivity, height_index=0):
    """Sensitivity at the source cell, in forward time order, per metre of layer thickness."""
    backward = sensitivity[0, :, :, height_index, SOURCE_LAT_IDX, SOURCE_LON_IDX]
    thickness = HEIGHT[height_index] - (HEIGHT[height_index - 1] if height_index > 0 else 0.0)
    return np.flip(backward, axis=1) / thickness


VALID_ROWS = [0, 2]


def test_flux_density_units_give_forward_ordered_source_cell_sensitivity(flexpart):
    """Flux-density units return the source-cell sensitivity in forward time order."""
    _, M = load(flexpart, output_units="ng/m2/s")

    np.testing.assert_allclose(M, expected_native_M(flexpart[2])[VALID_ROWS])


def test_total_mass_units_divide_by_cell_area_and_time_step(flexpart):
    """Total-mass units divide by the cell area and the time step."""
    _, M_flux = load(flexpart, output_units="ng/m2/s")
    _, M_mass = load(flexpart, output_units="ng")

    np.testing.assert_allclose(M_mass, M_flux / (source_cell_area_m2() * LOUTSTEP_S))


def test_mass_unit_conversion(flexpart):
    """ng and kg outputs differ by a factor of 1e12."""
    _, M_ng = load(flexpart, output_units="ng")
    _, M_kg = load(flexpart, output_units="kg")

    np.testing.assert_allclose(M_kg, M_ng * 1e12)


def test_higher_layer_uses_its_own_thickness(flexpart):
    """A higher height level is normalized by its own layer thickness."""
    _, M = load(flexpart, output_units="ng/m2/s", height_level_index=1)

    np.testing.assert_allclose(M, expected_native_M(flexpart[2], height_index=1)[VALID_ROWS])


def test_invalid_measurements_are_dropped_from_y_and_M_together(flexpart):
    """Invalid measurements are removed from y and the matching rows of M."""
    y, M = load(flexpart)
    _, M_all = load(flexpart, min_valid_value=-np.inf)

    np.testing.assert_array_equal(y, [1.0, 2.0])
    assert M.shape == (2, N_TIME)
    assert M_all.shape == (N_POINTSPEC, N_TIME)
    np.testing.assert_array_equal(M, M_all[VALID_ROWS])


# --- errors -------------------------------------------------------------------------

def test_unknown_units_raise(flexpart):
    """An unknown output_units value raises ValueError."""
    with pytest.raises(ValueError, match="output_units"):
        load(flexpart, output_units="lb")


def test_csv_with_wrong_row_count_raises(flexpart):
    """A CSV whose row count differs from the releases raises ValueError."""
    _, csv_path, _ = flexpart
    measurement_table().iloc[:2].to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="rows"):
        load(flexpart)


@pytest.mark.parametrize("column, offset", [("Longitude", 0.5), ("Start_h", 1)], ids=["coordinates", "times"])
def test_misaligned_csv_raises(flexpart, column, offset):
    """CSV coordinates or times not matching the releases raise ValueError."""
    _, csv_path, _ = flexpart
    table = measurement_table()
    table.loc[1, column] += offset
    table.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="not aligned"):
        load(flexpart)


def test_missing_output_file_raises(tmp_path, flexpart):
    """A directory without a grid_time file raises ValueError."""
    _, csv_path, _ = flexpart
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    with pytest.raises(ValueError, match="exactly one file"):
        loadFlexpartSRS(str(empty_dir), str(csv_path), SOURCE_LON, SOURCE_LAT, show_progress=False)


def test_several_output_files_raise(flexpart):
    """A directory with several grid_time files raises ValueError."""
    output_dir, _, sensitivity = flexpart
    write_netcdf(output_dir / "grid_time_19941027120000.nc", sensitivity)

    with pytest.raises(ValueError, match="exactly one file"):
        load(flexpart)
