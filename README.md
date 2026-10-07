# InversionToolbox
Standard methods of atmopsheric inverse modelling

## List of TODOs
### Implementation TODOs
TODO from article
- TODO center_c ladění - DONE: ne o moc lepší
- TODO zkusit naladit lambda/step_size/alpha na PAMILT_source bez korekce - zjistit přenosnost - toto jsem ještě nezkoušel - DONE: záleží na datech, obecně to neplatí (vygeneroval jsem v průběhu vytváření walkthrough-pamilt data kde to odpovídalo a kde vůbec)
- TODO zkusit znova sběhnout PAM_corr + Bayes model - DONE: stejně špatné (otázka: změnit PAM+ILT na 1 model PAMILT? když to spolu nefunguje, tak proč to zkoušet dohromady?)
- TODO PAMILT změnit na PAMILT_source walkthrough pokud se PAMILT ukáže nefunkční (PAMILT s korekcí na syntetice nefunguje)
- TODO Claude prompt na check PAMILT_source + PAMILT_correction s matlabem - DONE: je to exact match ( https://claude.ai/artifact/WYvZsRVSetp7NzVzWLH3Cy )
- TODO specificky začít: proč PAMILT_corr rozhodí source (1 iter corr) - nalezeno: *INICIALIZACE JE STRAŠNÁ* - efektivně M se vynásobí y_i/suma i-tého řádku, tedy x které je konstantní dá okamžitě exact fit
	- dodatek: zakomentovaná je i verze kde se dělí i-tou složkou M*x (verze odkomentovaná má M*1, kde 1 je jednotkový vektor - neboli suma i-tého řádku)


### Stylistics
- TODO změnit notace souborů na lowercase - je to velký refaktor, rád bych počkal až bude vše komplet odkývnuté a pak to aplikoval naráz (stoprocentně vzniknou chybky během toho)
- TODO PAMILT walkthrough (ať je to férové) - problém: nemohu zprovoznit PAMILT v efektivní podobě, nezdá se mi to - poznámka výše
- TODO odstranit unused soubory (pokud nějaké zbydou)
- TODO sběhnout ať bilineár ETEX běží na děleno 2
- TODO markdown eval-comparison (+ přejmenovat ETEX-final-runs, vyhnout se slovu srovnání)
- TODO popisky všude přidat extra pro začátečníka (vysvětlení ze standardní domény)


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
- DONE: walkthrough ETEX biascorr check pokud soubor neexistuje, spustí ten skript a varování, že to bude trvat dlouho (+ odhad běhu)
- DONE: PAMILT_source by měl být jako klasický algoritmus -> přidat tento článek: https://www.sciencedirect.com/science/article/pii/S0269749122020292 - tj PAMILT bez korekce
- DONE: přidat ETEX.mat file (ETEX1_biasCorr_data.mat) je dost malý na to aby nedělal trable
- DONE: odstranit y_std tam kde zbylo
- DONE: walkthrough-bilinear
- DONE: popisky ve walkthrough (PAMILT)
- DONE: convergence_limit_iter aktualizováno na počet, nikoliv +1.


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

Finally, for easier showcase, we also present `ETEX-eval-comparison` where you can see estimates produced by all 3 bilinear models (BiasCorr+LS-APC, BiasCorrGP+LS-APC, PAMILT).

### How to get ETEX dataset

A preprocessed version of Hysplit run on the ETEX (`.mat`) is containted within this GitHub project `/ETEX_hysplit_bilin_data/ETEX1_biasCorr_data.mat`.

The files for FLEXPART run on the ETEX are to be downloaded from following Zenodo dataset: TODO

# Questions/problems to check
TODO
