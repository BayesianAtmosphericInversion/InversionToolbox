# InversionToolbox
Standard methods of atmopsheric inverse modelling

## List of TODOs
### Implementation TODOs
TODO from article (vypadá to, že vše je done)
- TODO poprosit o poslední kontrolu pozitivity (na to jsem zapomněl, byla tam tehdy změna)


### Stylistics
- TODO změnit notace souborů na lowercase - je to velký refaktor, rád bych počkal až bude vše komplet odkývnuté a pak to aplikoval naráz (stoprocentně vzniknou chybky během toho)
- TODO odstranit unused soubory (pokud nějaké zbydou)


#### Done
Done list byl flushnutý pro přehlednost
- DONE: struktura walkthrough PAMILT aby tam fungoval PAMILT (sparse SRS matice M)
- DONE: walkthrough popisky syntetika
- DONE: popisky všude přidat extra pro začátečníka (vysvětlení ze standardní domény)
- DONE: markdown eval-comparison (+ přejmenovat ETEX-final-runs, vyhnout se slovu srovnání)
- DONE: PAMILT walkthrough
- DONE: Claude prompt na check PAMILT_source + PAMILT_correction s matlabem - je to exact match ( https://claude.ai/artifact/WYvZsRVSetp7NzVzWLH3Cy )
- DONE: sběhnout ať bilineár ETEX běží na děleno 2
- DONE: PAMILT update popisků metod a kódu po úpravě early stoppingu 
- DONE: poznamenat kolem návratových hodnot validitu rozptylu pozitivity - nakonec řešení jen poznámka do docstringu (přijde mi, že to je dostatečné - můžeme probrat)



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
- Preprocess data, for example scale `y, M = scaleData(y,M)` (optional)
	- We provide tools for whiteing, subtracting background and scaling data in `general_utils.dataPrep` 
	- For scaling, we provide a generic `scaleData` and variants specific for Gibbs and PAMILT
- Construct a model `my_model = Sparse()` (or any other model)
	- Optionally with parameters, check docstring for their description
- Fit the model `my_model.fit(y,M)`
	- Bias-corr requires additional SRS-matricies in fit, check docstring for description
	- By-default, models check convergence by rate of change of `x_hat`, `V_hat` and `omega_hat`.
- Get results via fitted values `mu_x, sigma_x, omega_hat = my_model.getFittedValues()`
- Get prediction `yPredict, yStd = my_model.predict(M)`
- Run visualisations from `general_utils.vizTools`

You may also check out our walkthrough notebooks ran on synthetic data or our walkthrough notebooks ran on ETEX dataset.

We recommend starting with `walkthrough-starter` where are all essentials shown, as well as how to work with Vartiational Bayes (VB) models. At the end of the notebook you will also find how to utilize Gibbs models and pass in `x_0` to them.

Other walkthrough-specific notebooks include `walkthrough-bilinear` (showcasing BiasCorr/BiasCorrGP) and `walkthrough-pamilt` (showcasing PAMILT with only source term - PAMILT source - and full PAMILT - combination of PAMILT source and correction). We also provide `walkthrough-ETEX` notebooks.

Finally, for easier showcase, we also present `ETEX-bilinear-final-runs` where you can see estimates produced by all 3 bilinear models (BiasCorr+LS-APC, BiasCorrGP+LS-APC, PAMILT).

### How to get ETEX dataset

A preprocessed version of Hysplit run on the ETEX (`.mat`) is containted within this GitHub project `/ETEX_hysplit_bilin_data/ETEX1_biasCorr_data.mat`.

The files for FLEXPART run on the ETEX are to be downloaded from following Zenodo dataset: TODO

# Questions/problems to check
TODO
