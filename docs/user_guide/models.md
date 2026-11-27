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
