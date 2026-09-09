# InversionToolbox
Standard methods of atmopsheric inverse modelling

## List of TODOs
### Implementation TODOs
TODO from article
- TODO center_c ladění - DONE: ne o moc lepší
- TODO zkusit naladit lambda/step_size/alpha na PAMILT_source bez korekce - zjistit přenosnost - toto jsem ještě nezkoušel
- TODO zkusit znova sběhnout PAM_corr + Bayes model - DONE: stejně špatné (otázka: změnit PAM+ILT na 1 model PAMILT? když to spolu nefunguje, tak proč to zkoušet dohromady?)

### Stylistics
- TODO popisky ve walkthrough (PAMILT)
- TODO přidat ETEX.mat file (ETEX1_biasCorr_data.mat) je dost malý na to aby nedělal trable
- TODO walkthrough ETEX biascorr check pokud soubor neexistuje, spustí ten skript a varování, že to bude trvat dlouho (+ odhad běhu)
- TODO změnit notace souborů na lowercase (doma)
- TODO PAMILT_source by měl být jako klasický algoritmus - TODO tento článek: https://www.sciencedirect.com/science/article/pii/S0269749122020292 - tj PAMILT bez korekce
	- název je ale divný - zeptat se Shenga až to bude ready
- TODO problém: DONE(?) scalePAMILT nechť vrací škálovací faktor a ten bude brát PAMILT_source
	- problém s aktuálním přístupem je kombinace s PAMILT_corr

#### Done
- DONE: plot boundary u všech plotů scatter tam nastavit [1.1*min(y,yPredict,0); 1.1*max(y,yPredict)]
- DONE: from vb_lin.Sparse import Sparse -> from vb_lin import Sparse (pozn: změna __init__.py) 
- DONE: PAMILT_source změnit defaultní iterace
- DONE: u np.ones() v x0 změnit vizualizaci/přidat vizualizaci ať tam je vidět kontrast
- DONE: přidat plt.show() u grafů
- DONE: show-progress bar Gibbs True v rámci walkthrough (trvá déle než VB ať to člověka nezastraší)
	- změna: přidán progress bar do ETEXů
- DONE: walkthrough-ETEX rozdělit a přejmenovat
- DONE: popisky ve walkthrough (non-PAMILT)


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

