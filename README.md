# InversionToolbox
Standard methods of atmopsheric inverse modelling

## List of TODOs
### Implementation TODOs
TODO from article (vypadá to, že vše je done)
- TODO poprosit o poslední kontrolu pozitivity (na to jsem zapomněl, byla tam tehdy změna)
- TODO early stop na ETEXu pro PAMILT (+ mrknout na 1-iter PAMILT na syntetice [jen test pro zajímavost])


### Stylistics
- TODO odstranit unused soubory (pokud nějaké zbydou)
- TODO všimnul jsem si, že GIT na Windows nevzal kapitalizaci jmen souborů při pushnutí... takže to budu muset znova přejmenovat (všiml jsem si toho až při pullu na svůj Linux) - TODO doma zkontrolovat!!!


#### Done
Done list byl flushnutý pro přehlednost
- DONE: struktura walkthrough PAMILT aby tam fungoval PAMILT (sparse SRS matice M)
- DONE: walkthrough popisky syntetika
- DONE: popisky všude přidat extra pro začátečníka (vysvětlení ze standardní domény)
- DONE: markdown eval-comparison (+ přejmenovat ETEX-final-runs, vyhnout se slovu srovnání)
- DONE: PAMILT walkthrough
- DONE: Claude prompt na check PAMILTSource + PAMILTCorrection s matlabem - je to exact match ( https://claude.ai/artifact/WYvZsRVSetp7NzVzWLH3Cy )
- DONE: sběhnout ať bilineár ETEX běží na děleno 2
- DONE: PAMILT update popisků metod a kódu po úpravě early stoppingu 
- DONE: poznamenat kolem návratových hodnot validitu rozptylu pozitivity - nakonec řešení jen poznámka do docstringu (přijde mi, že to je dostatečné - můžeme probrat)
- DONE: změna notace souborů na lowercase (snake_case moduly, PascalCase třídy s velkými akronymy např. `PAMILTSource`, `index_L` místo `indexL`, `noise_var` místo `noiseVar`)
- DONE: sběhnout walkthrough_ETEX_bilinear část BiasCorrGP
- DONE: TBq není na ETEXu, tam je kg - což někde jinde mám
- DONE: early stop na ETEXu pro PAMILT (+ mrknout na 1-iter PAMILT na syntetice [jen test pro zajímavost])



### Stylistic/code review TODOs
- explicitly write all versions of run_ETEX.py code for clarity
- remove unused/test files (such as walkthrough-BIAS)
- **At the end: package as project**


## Content
Structure of the code:
- models -> 3 types of models:
	-    vb_lin -> 3 models Sparse/Ridge/LSAPC
	- gibbs_lin -> 3 models Sparse/Ridge/LSAPC
	- bias_corr -> 3 models ElasticBilinear/ElasticGPBilinear/PAMILTCorrection
	- optimization -> 1 model PAMILTSource
- general_utils -> contains data preparation/basic synth data generation/vizualization tools/load structured FLEXPART data as SRS matrix


## How to run
All models follow scikit-like structure. Supposing measurements are `y` and SRS-matrix is `M` (`y ~ Mx`).
- Preprocess data, for example scale `y, M = scaleData(y,M)` (optional)
	- We provide tools for whiteing, subtracting background and scaling data in `general_utils.data_prep` 
	- For scaling, we provide a generic `scaleData` and variants specific for Gibbs and PAMILT
- Construct a model `my_model = Sparse()` (or any other model)
	- Optionally with parameters, check docstring for their description
- Fit the model `my_model.fit(y,M)`
	- Bias-corr requires additional SRS-matricies in fit, check docstring for description
	- By-default, models check convergence by rate of change of `x_hat`, `V_hat` and `omega_hat`.
- Get results via fitted values `mu_x, sigma_x, omega_hat = my_model.getFittedValues()`
- Get prediction `yPredict, yStd = my_model.predict(M)`
- Run visualisations from `general_utils.viz_tools`

You may also check out our walkthrough notebooks ran on synthetic data or our walkthrough notebooks ran on ETEX dataset.

We recommend starting with `walkthrough_starter` where are all essentials shown, as well as how to work with Vartiational Bayes (VB) models. At the end of the notebook you will also find how to utilize Gibbs models and pass in `x_0` to them.

Other walkthrough-specific notebooks include `walkthrough_bilinear` (showcasing `ElasticBilinearModel` and `ElasticGPBilinearModel`) and `walkthrough_pamilt` (showcasing PAMILT with only source term - `PAMILTSource` - and full PAMILT - combination of `PAMILTSource` and `PAMILTCorrection`). We also provide `walkthrough_ETEX_*` notebooks (`linear`, `bilinear`, `pamilt`, `pamilt_paramsearch`).

Finally, for easier showcase, we also present `ETEX_bilinear_final_runs` where you can see estimates produced by all 3 bilinear models (`ElasticBilinearModel`+LS-APC, `ElasticGPBilinearModel`+LS-APC, PAMILT).

### How to get ETEX dataset

A preprocessed version of Hysplit run on the ETEX (`.mat`) is containted within this GitHub project `/ETEX1_hysplit_bilin_data/ETEX1_biasCorr_data.mat`.

The files for FLEXPART run on the ETEX are to be downloaded from following Zenodo dataset: TODO

# Questions/problems to check
TODO
