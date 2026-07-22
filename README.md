# InversionToolbox
Standard methods of atmopsheric inverse modelling

## List of TODOs
### Implementation TODOs
- re-check numerical stability
- PAMILT introduction check
- PAMILT TODO odstranit vše krom origo PAMILTu
- add visual feedback to loadEtex
- TODO varianty s počátečním x_0 !!!


### Stylistic/code review TODOs
- run pylint and stylize
- recheck doc-comments for PAMILT
- explicitly write all versions of runEtex.py code for clarity
- remove walkthrough-BIAS
- TODO re-run Tonča's GPBiasCorr for testing
- TODO přidat rozdělení PAMILT na PAMILT (x+k) a LASSO TV (x)
- **At the end: package as project**


## Content
Structure of the code:
- models -> 3 types of models:
	-    vb_lin -> 3 models Sparse/Ridge/LSAPC
	- gibbs_lin -> 3 models Sparse/Ridge/LSAPC
	- bias_corr -> 2 models ElasticBilinear/ElasticGPBilinear
	- optimization -> 5 variants of PAMILT - TODO
- general_utils -> contains data preparation/basic synth data generation/vizualization tools/load structured FLEXPART data as SRS matrix


## How to run
All models follow scikit-like structure. Supposing measurements are `y` and SRS-matrix is `M` (`y ~ Mx`).
- Scale data `y, M = scaleData(y,M)` (optional)
- Construct a model `my_model = Sparse()` (or any other model)
	- Optionally with parameters, check docstring for their description
- Fit the model `my_model.fit(y,M)`
	- Bias-corr requires additional SRS-matricies in fit, check docstring for description
	- By-default, models check convergence by rate of change of `x_hat`, `V_hat` and `omega_hat`.
- Get results via fitted values `mu_x, sigma_x, omega_hat = my_model.getFittedValues()`
- Get prediction `yPredict, yStd = my_model.predict(M)`
- Run visualisations

You may also check out our walkthrough notebooks ran on synthetic data or our walkthrough notebooks ran on ETEX dataset.

### How to get ETEX dataset

TODO - link na zenodo dataset nejspíše

# Questions/problems to check
- loadFlexpart.py nevede ke stejné matici, protože jiný transportní model


# Rundown of changes
- minor renames
- re-work of convergence checker (which was done poorly)
- loadFlexpart.py
- inclusion of Tonča's GPBiasCorr
- PAMILT
