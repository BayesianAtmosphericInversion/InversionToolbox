# InversionToolbox
Standard methods of atmopsheric inverse modelling

## List of TODOs
### Implementation TODOs
- Gibbs: skip 0-columns for numerical stability with warning
- minor update of plots
- walkthrough Bias: add noisy showcase of Gibbs
- runEtex: showcase LS-APC Gibbs with BiasCorr
- control elements of Gibbs inside BiasCorr (minor, just better reset of samples etc.)
	- maybe via kwargs -> more general, could prove useful for future models
- recheck code in terms of consistent usage of get_params (small rewrite)
- convergence checker
- GPBilinear
### Stylistic/code review TODOs
- run pylint and stylize
- import syntax checker of type for easier usage
- recheck doc-comments, add where missing
- recheck code and add _ where private things are used to not overwhelm user
- explicitly write all versions of runEtex.py code for clarity


## Content
Structure of the code:
- models -> 3 types of models:
	- vb_lin -> 3 models Sparse/Ridge/LSAPC
	- gibbs_lin -> 3 models Sparse/Ridge/LSAPC
	- bias_corr -> for now just ElasticBilinear
- general_utils -> contains dataPrep/synthDataGeneration/vizualizationTools

## How to run
TODO

