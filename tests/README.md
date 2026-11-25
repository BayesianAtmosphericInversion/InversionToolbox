# Tests README

Install the package with the test extra, then run from the repository root:

```bash
pip install -e ".[test]"
python -m pytest
```

The tests import the installed `inversion_toolbox` package; pytest settings (`testpaths`, and `pythonpath = ["tests"]`
so test modules can import `conftest` and `model_factories`) live in `pyproject.toml` under `[tool.pytest.ini_options]`.

All synthetic data carry small Gaussian noise (1% of the signal RMS). Each model is tested on a
source `x_true` that matches its prior: low-norm for Ridge, sparse for Sparse, and smooth + sparse
for LS-APC and PAMILT (see `PRIOR_DATA` in `model_factories.py`).

```
tests/
├── conftest.py                     shared data fixtures: prior-matched sources (low-norm, sparse,
│                                   smooth + sparse), a generic dense problem, biased data for bias correction
├── model_factories.py              model constructors with small, quiet defaults; maps each model to its prior-matched data
├── test_shapes.py                  shape consistency of all fitted values, predictions, history and samples across
│                                   every model and wrapper, incl. positivity, prior-guess and warm-start paths
├── test_coding_style.py            Pylint score (project config in pyproject.toml) of src/inversion_toolbox,
│                                   scripts and tests is at least 9.0; skipped if pylint is not installed
├── test_comment_density.py         (comment + docstring lines) / (code + comment + docstring lines) of
│                                   models + general_utils + scripts lies within 30-60%
│
├── utils/                          src/inversion_toolbox/models/model_utils.py
│   ├── test_truncated_normal.py    truncated-normal moments vs scipy, in the normal and both far-tail cases
│   ├── test_tv_operators.py        gradFwd / gradAdj are exact adjoints; forward difference of known vectors
│   └── test_gcv.py                 GCV function vs the textbook matrix formula; gcv() finds its minimum;
│                                   gcv() and recoverGCVLambdas() agree; csvd output
│
├── models/                         linear Bayesian (VB, Gibbs) and optimisation (PAMILTSource) models
│   ├── test_model_contract.py      fit returns self; accessors raise before fit; output shapes;
│   │                               history length; rmse; TrueReleaseModel contract
│   ├── test_recovery.py            Bayesian models recover x_true to 5%; seeded Gibbs is reproducible
│   │                               (PAMILT excluded: slow convergence by design, see docstring)
│   ├── test_prior_x0.py            x_0 = 0 gives the same fit as no x_0 (VB and Gibbs);
│   │                               a prior guess pulls an underdetermined fit towards it
│   ├── test_positivity.py          positivity=True keeps VB estimates, every Gibbs sample and PAMILTSource non-negative
│   ├── test_warm_start.py          skip_standard_init continues from the fitted state, resets history/samples,
│   │                               keeps lambda_reg; raises a clear error on a never-fitted model
│   ├── test_convergence_warnings.py  ConvergenceWarning on short runs, none on converged or disabled checks;
│   │                               "skipping check" warning when the window cannot be filled
│   ├── test_early_stopping.py      PAMILTSource / PAMILTCorrection stop on x, h and mean-x tolerances;
│   │                               full run when disabled; convergence check skipped after an early stop
│   └── test_edge_cases.py          single source element; all-zero column in M; underdetermined problem (p < n)
│
├── bias_corr/                      bias-correction meta-estimators
│   ├── test_second_moment.py       MTM_tilde = E[M_tilde^T M_tilde] for Elastic and ElasticGP,
│   │                               with and without correction variance
│   ├── test_elastic_true_release.py  ElasticBilinearModel around TrueReleaseModel: shapes, predict uses M_tilde,
│   │                               bias correction reduces the misfit
│   ├── test_elastic_gp_true_release.py  one ElasticGPBilinearModel run around TrueReleaseModel: shapes, predict,
│   │                               misfit reduction, GP history, real-scale corrections, convergence check
│   ├── test_index_L_validation.py  invalid index_L raises (above diagonal, diagonal, shape); valid one fits;
│   │                               missing index_L warns
│   ├── test_pamilt_location.py     PAMILT robust location: constant input, shift/scale equivariance,
│   │                               outlier rejection, order invariance, input validation
│   └── test_pamilt_scaling.py      scale_factor maps x_hat to physical units in getFittedValues,
│                                   history and predict (PAMILTSource and PAMILTCorrection)
│
└── general_utils/                  src/inversion_toolbox/general_utils/
    ├── test_data_prep.py           VB / Gibbs / PAMILT scaling, drop/restore zero columns, whitening,
    │                               lambdaGCVPAMILT
    └── test_load_flexpart.py       loadFlexpartSRS on a tiny synthetic FLEXPART file: time flip, grid snap,
                                    layer thickness, unit conversion, invalid-row filtering, input errors
```
