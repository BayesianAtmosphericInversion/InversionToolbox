# Models

All models estimate the source term `x` in `y = M x + e`. They differ in how `x` is regularized (the prior) and how
the estimate is computed. The articles behind each model are listed in {doc}`../references`.

## Overview

| Model | Family | Prior / regularization of `x` |
|---|---|---|
| {class}`~inversion_toolbox.models.vb_lin.Ridge` | Variational Bayes | one common precision `v` for all elements (`v I`) |
| {class}`~inversion_toolbox.models.vb_lin.Sparse` | Variational Bayes | one precision per element (diagonal `V`), favours sparse `x` |
| {class}`~inversion_toolbox.models.vb_lin.LSAPC` | Variational Bayes | `L V L^T` decomposition, favours sparse and smooth `x` |
| {class}`~inversion_toolbox.models.gibbs_lin.GibbsRidge` | Gibbs sampling | as Ridge |
| {class}`~inversion_toolbox.models.gibbs_lin.GibbsSparse` | Gibbs sampling | as Sparse |
| {class}`~inversion_toolbox.models.gibbs_lin.GibbsLSAPC` | Gibbs sampling | as LSAPC |
| {class}`~inversion_toolbox.models.optimisation.PAMILTSource` | Optimisation | L1-norm and total variation (TV) penalty |

The bias-correction models wrap one of the models above and additionally correct systematic errors of `M`, see
{doc}`bias_correction`:

| Model | Wraps | Correction |
|---|---|---|
| {class}`~inversion_toolbox.models.bias_corr.ElasticBilinearModel` | a Variational Bayes or Gibbs model | spatial (horizontal, vertical) and temporal shifts, with a structured prior over related measurements |
| {class}`~inversion_toolbox.models.bias_corr.ElasticGPBilinearModel` | a Variational Bayes or Gibbs model | the same shifts with Gaussian Process priors |
| {class}`~inversion_toolbox.models.bias_corr.PAMILTCorrection` | an optimisation model (PAMILTSource) | one multiplicative coefficient per measurement |

{class}`~inversion_toolbox.models.true_release_model.TrueReleaseModel` fixes `x` to a known source term and only
estimates the noise precision; it is used as the inner model to test the bias-correction models on synthetic data.

### Choosing a model
If you want to choose a model, we recommend deciding based on the following questions.

**1. Which family of models?**
- Do you need uncertainty? If yes, use a Bayesian model - either `vb_lin` or `gibbs_lin` - they provide not only a point estimate, but also its uncertainty (the posterior covariance, e.g. a standard deviation for each element).
  You can then choose between:
  - cheap VB, which underestimates the uncertainty,
  - or more expensive Gibbs, which, depending on the data, may be less numerically stable.
- If you do not need uncertainty, the optimisation model (`PAMILTSource`) will serve you well too. See below PAMILT source term being described (if you think it might fit your data better, use it, but it will not provide uncertainty).

**2. Which specific model?**
Once the family is chosen, look for a specific model that might fit your data. For Bayesian models, the toolbox currently provides 3 different models with the following properties:
- Ridge = penalises the size of `x_hat` (Euclidean norm), it pushes all elements towards low values,
- Sparse = penalises the non-zero `x_hat` values (enforces sparsity), it tries to keep as many zeroes as possible,
- LS-APC = penalises both the differences between neighbouring elements of `x_hat` and the non-zeroes (enforces smoothness and sparsity). The balance is set by `l_0`: `l_0 = -1` (default) for maximum enforcement of smoothness, `l_0 = 0` for maximum enforcement of sparsity. Both are, however, enforced in either case, since `l_0` is only the prior value and the coupling between neighbours is estimated from the data.

For optimisation methods, the toolbox contains PAMILT's source term model. This model can serve different purposes depending on the weighting parameter `alpha` (between 0 and 1, default 0.1):
- the larger it is, the more sparsity (higher penalty on non-zeroes),
- the smaller it is, the more weight on the total variation term, which enforces a piecewise-constant shape (like smoothness, but it allows sharp, "staircase-like" steps in `x_hat`).

**3. Bias correction?**
At that point, try your model and ask yourself: do you want to spend more time trying for a better solution? If yes, consider whether the SRS matrix can be corrected for bias by applying a bias correction technique on top of your chosen model (see {doc}`bias_correction`). Beware: the Bayesian bias corrections require supporting SRS matrices (`Mh`, `Mv`, `Mt`).

Note: how do I know these things prior to modelling? You cannot know for certain, but utilise your domain knowledge. An honest example: if you were modelling ETEX, you would not trust an estimate in which 100% of the emissions happened on the very first day (such an estimate does not make any sense).  

## Variational Bayes and Gibbs sampling

Both families estimate the posterior distribution of `x`, so they return its mean and covariance, together with the
precision of the measurement noise `omega_hat`.

- **Variational Bayes** (`vb_lin`) iterates closed-form updates of the posterior moments. It is fast and
  deterministic; `iter_count` (default 100) sets the number of iterations.
- **Gibbs sampling** (`gibbs_lin`) draws samples from the posterior, one element of `x` at a time. It is slower, but
  does not rely on the variational approximation. The first `warmup` samples (default 100 of `iter_count=1100`) are
  discarded; `seed` makes a run reproducible. The kept samples are returned by `getFittedSamples()`. After `fit()`,
  the attributes `x_hat`, `omega_hat`, `V_hat`, ... hold the *last sample*; the posterior means are returned by
  `getFittedValues()`.

Both families accept a prior guess of the source term, `x_0`, which becomes the prior mean of `x`; the end of the
{doc}`first walkthrough <../examples/notebooks/01-walkthrough_starter>` shows it with the Gibbs models.

## Optimisation models

{class}`~inversion_toolbox.models.optimisation.PAMILTSource` returns a point estimate of `x`, found by gradient
descent on a data-fit term plus the L1 and TV penalties. There is no posterior covariance and no noise precision.
The weight of the penalty, `lambda_reg`, is selected by Generalized Cross-Validation when left at `None`, and `alpha`
balances the L1 term against the TV term. On its own it is the source-term part of PAMILT; the full PAMILT method is
`PAMILTSource` inside {class}`~inversion_toolbox.models.bias_corr.PAMILTCorrection`.

## Positivity

A source term is usually non-negative. With `positivity=True`:

- the Variational Bayes models replace the Gaussian posterior of `x` by the moments of a normal distribution
  truncated to `[0, +inf)`; `correct_positivity_sigma=True` (the default) additionally estimates the off-diagonal
  terms of the covariance,
- the Gibbs models sample each element from a truncated normal distribution,
- PAMILTSource sets negative elements to zero after each step.

## Convergence

The models run a fixed number of iterations, `iter_count`. With `flag_check_convergence=True`, the change of the
estimates over the last `convergence_limit_iter` iterations is checked at the end of `fit()`, and a
{class}`~inversion_toolbox.models.general_model.ConvergenceWarning` is issued if they have not settled; increase
`iter_count` in that case. The optimisation models (PAMILTSource, PAMILTCorrection) can also stop early with
`early_stop_flag=True`.
