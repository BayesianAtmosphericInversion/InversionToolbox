# InversionToolbox
Standard methods of atmopsheric inverse modelling

## List of TODOs
### Implementation TODOs
TODO from article
- TODO center_c ladění - DONE: ne o moc lepší
- TODO zkusit naladit lambda/step_size/alpha na PAMILT_source bez korekce - zjistit přenosnost - toto jsem ještě nezkoušel
- TODO zkusit znova sběhnout PAM_corr + Bayes model - DONE: stejně špatné (otázka: změnit PAM+ILT na 1 model PAMILT? když to spolu nefunguje, tak proč to zkoušet dohromady?)

### Stylistic/code review TODOs
- explicitly write all versions of runEtex.py code for clarity
- remove unused/test files (such as walkthrough-BIAS)
- **At the end: package as project**


## Content
Structure of the code:
- models -> 3 types of models:
	-    vb_lin -> 3 models Sparse/Ridge/LSAPC
	- gibbs_lin -> 3 models Sparse/Ridge/LSAPC
	- bias_corr -> 3 models ElasticBilinear/ElasticGPBilinear/PAMILT_correction
	- optimization -> 1 model PAMILT_source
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
TODO


# Rundown of changes
- minor renames
- re-work of convergence checker (which was done poorly)
- loadFlexpart.py
- inclusion of Tonča's GPBiasCorr
- PAMILT
- x_0 models
- add visual feedback to loadEtex
- split of PAMILT: PAMILT_correction (h) & PAMILT_source (x)
- cartopy is not a hard dependency, but soft one as only 1 method needs it

