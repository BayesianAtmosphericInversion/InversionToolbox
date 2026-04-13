# InversionToolbox
Standard methods of atmopsheric inverse modelling

## List of TODOs
### Implementation TODOs
- runEtex: showcase LS-APC Gibbs with BiasCorr
- GPBilinear


### Skipped
Following were skipped as walkthrough bias will no longer be part of showcase (does not showcase model properly -> will be shown on ETEX dataset).
- walkthrough Bias: add noisy showcase of Gibbs
- walkthrough Bias: revision of input needed
	- older version had a bug where everything pointed to indexes1 -> easier 


### Stylistic/code review TODOs
- run pylint and stylize
- import syntax checker of type for easier usage
- recheck doc-comments, add where missing
- recheck code and add _ where private things are used to not overwhelm user
- explicitly write all versions of runEtex.py code for clarity
- remove walkthrough-BIAS
- **At the end: package as project**


## Content
Structure of the code:
- models -> 3 types of models:
	-    vb_lin -> 3 models Sparse/Ridge/LSAPC
	- gibbs_lin -> 3 models Sparse/Ridge/LSAPC
	- bias_corr -> for now just ElasticBilinear + TODO add ElasticGPBilinear
- general_utils -> contains data preparation/basic synth data generation/vizualization tools


## How to run
TODO


# Questions/problems to check
- Found new problem: scipy nnls different versions
    - root cause of gibbs methods and the collapse was found: NNLS returned flat 0s
    - bug introduced in newer version of scipy (found when operating on two different versions of numpy+scipy)
    - as a result, added temp rescaling before calling NNLS as it rescales incorrectly inside
    - when nnls got fixxed, it no longer produced the collapse to 0 or weird solutions
    - still, added option to skip columns with 0 dot product - default false
    - is it ok? - ok
- Figgured out:
    - Given randomly generated corrections, ground truth for Hh/Hv/Ht is not recovered even if x_hat is fixed (checked against Tonča's implementation of BiasCorr \[Sheng\])
        - both result in prioritizing the first -> randomize order?
        - from few runs, seems to do almost nothing - results in same estimate, but different corrections
    - Showcase of BiasCorr on etex, not BiasCorr notebook as randomly generated Hh/Hv/Ht has no physical meaning thus it cannot be found and model suffers
        - if randomized order helps


# Rundown of changes
- convergence checker VB+G
- walkthrough bias - skipped (showcase still present)
- control for warmup after first iter (BiasCorr)
- refactor
- renaming of get_params (small rewrite)
- minor update of plots
- control elements of Gibbs inside BiasCorr (minor -> warmup)
- log plots
- convergence checker BiasCorr
- Gibbs: skip 0-columns for numerical stability - optional param
- no more walkthrough-BIAS -> after consultation decided it does not showcase the algorithm correctly when using randomly generated Ms
- BiasCorr is order-specific - tested both randomized order and keep order on ETEX for LSAPC
