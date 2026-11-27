# Data

## Synthetic data

`inversion_toolbox.general_utils.data_generation_test_only` generates synthetic problems for demonstrations
and tests:

- {func}`~inversion_toolbox.general_utils.data_generation_test_only.generateData` returns `y, M, x_true` with
  `y = M x_true` (+ Gaussian noise of variance `noise_var`).
- {func}`~inversion_toolbox.general_utils.data_generation_test_only.generateBiasedData` returns
  `y, M, M1, M2, M3, x_true`, where `y` is generated from the biased matrix `M + H1 M1 + H2 M2 + H3 M3`; it is used to
  test the bias-correction models.

## ETEX: HYSPLIT data (included)

The European Tracer Experiment (ETEX-1, 1994) released perfluorocarbon tracer in a controlled way in Monterfil,
France; it was measured by stations over Europe. Since the release is known, the estimates can be compared with the
true source term `x_true`.

`data/ETEX1_hysplit_bilin_data/` contains the ETEX-1 SRS matrices computed with the HYSPLIT model:

- `ETEX1_biasCorr_data.mat` (HDF5-based MATLAB file, read with h5py):
  - `M`: the SRS matrix, 5040 measurements (168 stations x 30 measurements each) x 142 hourly source time steps;
    `y = M x` is in ng and `x_true` is the true release in ng,
  - `y`, `y_loaded`: the measurements (`y_loaded` with negative flags for invalid measurements),
  - `ind0` / `ind1`: MATLAB (1-based) indices of the invalid / valid measurements,
  - `M_S_all`, `M_J_all`, `M_V_all`, `M_Z_all`: the SRS matrix with the receptors shifted by 0.5 to 4 degrees
    in each direction, and `M_tm1_all` / `M_tp1_all`: shifted by one time step, from which the correction
    matrices `Mh`, `Mv`, `Mt` of the bias-correction models are built,
- `stationlist`: the station coordinates,
- `readme.txt`: a description of the file contents (in Czech).

Loading and preprocessing of this data are shown in the walkthroughs
{doc}`../examples/notebooks/03-walkthrough_ETEX_linear`,
{doc}`../examples/notebooks/04a-walkthrough_ETEX_bilinear` and
{doc}`../examples/notebooks/04b-walkthrough_ETEX_PAMILT`.

## ETEX: FLEXPART data (download)

The FLEXPART run of ETEX-1 is too large for the repository. Download the `ETEX_box` directory from Zenodo
([10.5281/zenodo.24584567](https://doi.org/10.5281/zenodo.24584567)) and place it in `data/ETEX_box/`.

{func}`~inversion_toolbox.general_utils.load_flexpart.loadFlexpartSRS` builds `y` and `M` from the FLEXPART output
and the measurement table, for a given source location. Reading the FLEXPART files takes minutes, so save the result
(e.g. with `np.savez`), as shown in {doc}`../examples/notebooks/05-walkthrough_FLEXPART_ETEX_load`.

## Paths

The walkthrough notebooks are meant to be run with `walkthroughs/` as the working directory: they read data from
`../data/` and results from `../results/`. The scripts in `scripts/` resolve their paths from their own location and
can be run from any working directory, e.g. `python scripts/run_ETEX_BiasCorr.py`.
