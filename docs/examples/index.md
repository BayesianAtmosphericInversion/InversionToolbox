# Examples

The walkthrough notebooks from `walkthroughs/`, shown with their saved outputs (they are not re-run when the
documentation is built). To run them yourself, install the `notebooks` extra and start Jupyter with
`walkthroughs/` as the working directory; data are read from `../data/` and results from `../results/`.

We recommend starting with the first walkthrough, which shows all the essentials on the Variational Bayes models
and, at the end, the Gibbs models.

## Synthetic data

```{toctree}
:maxdepth: 1

notebooks/01-walkthrough_starter
notebooks/02a-walkthrough_bilinear
notebooks/02b-walkthrough_PAMILT
```

## ETEX, HYSPLIT data

```{toctree}
:maxdepth: 1

notebooks/03-walkthrough_ETEX_linear
notebooks/04a-walkthrough_ETEX_bilinear
notebooks/04b-walkthrough_ETEX_PAMILT
notebooks/ETEX_bilinear_final_runs
```

## ETEX, FLEXPART data

```{toctree}
:maxdepth: 1

notebooks/05-walkthrough_FLEXPART_ETEX_load
```
