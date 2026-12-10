# References

## How to cite this toolbox

TODO(placeholder): citation of the toolbox - will be added once it is released as a paper.

## Methods

The articles each model implements, as cited in the model docstrings.

| Model | Reference |
|---|---|
| `Ridge` | <https://doi.org/10.1007/978-94-017-2219-3_3> |
| `Sparse` | <https://jmlr.csail.mit.edu/papers/v1/tipping01a.html> |
| `LSAPC` | <https://doi.org/10.5194/gmd-9-4297-2016> |
| `GibbsRidge`, `GibbsSparse`, `GibbsLSAPC` | <https://doi.org/10.48550/arXiv.1706.06908> |
| `GibbsLSAPC` (application) | <https://doi.org/10.5194/gmd-13-5917-2020> |
| `ElasticBilinearModel` | <https://doi.org/10.1016/j.jhazmat.2021.127776> |
| `ElasticGPBilinearModel` | <https://doi.org/10.1016/j.jhazmat.2026.141523> |
| `PAMILTCorrection`, `PAMILTSource` (PAMILT) | <https://doi.org/10.1016/j.jhazmat.2022.129806>, corrigendum <https://doi.org/10.1016/j.jhazmat.2022.130611> |
| `PAMILTSource` (as its own algorithm) | <https://doi.org/10.1016/j.envpol.2022.120814> |

## Numerical tools

| Tool | Reference |
|---|---|
| Generalized Cross-Validation (`gcv`, `csvd`), ported from P.C. Hansen's Regularization Tools | <https://doi.org/10.1007/s11075-007-9136-9>; G. Wahba, "Spline Models for Observational Data", SIAM, 1990 |
| Second moment of the multivariate truncated normal (`positivitySigmaCorrection`) | <https://doi.org/10.1016/j.cviu.2015.11.010> |
| Robust location (reweighted MCD) in `PAMILTCorrection` | Rousseeuw & Leroy (1987); Hubert, Debruyne & Rousseeuw (2018), <https://arxiv.org/abs/1709.07045> |
