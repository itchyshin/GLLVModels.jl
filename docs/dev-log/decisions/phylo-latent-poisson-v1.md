# `fit_phylo_latent_poisson_gllvm`: multi-trait Poisson `phylo_latent` (v1)

**Status:** implemented on a local branch for scorecard row `str_phylo_latent_poisson`
(was `MISSING_IN_JULIA`).

## Decision 1: new name, not a `family` keyword on `fit_phylo_latent_gllvm`

`fit_phylo_latent_gllvm(Y, species; d, tree, ...)` already exists, is exported and returns a
`PrecisionMultivariateFit` (Gaussian, closed-form marginal). A `family =` keyword would change
its signature, docstring and return type by dispatch on a keyword. The new exported function
`fit_phylo_latent_poisson_gllvm(Y, species; d, tree, ...)` returns a new `PhyloLatentPoissonFit`
and leaves every existing method untouched. A family-dispatching front door can be added later
without breaking this name.

## Decision 2: the model is R's `phylo_latent`, not the S1 proof's orientation

The earlier scope note (rec) described promoting `src/phylo_poisson_xlv.jl` with parameters
`[beta; vec(Lambda); log sigma_phy]`. That proof has a per-row phylogenetic random intercept and
iid site scores, which is not what R's `phylo_latent(species, d = K, unique = FALSE)` fits. R's
model is

    eta[t, o] = beta[t] + sum_k Lambda[t, k] * g_k[species(o)],   g_k ~ N(0, A),

with `A` the unit-height tree correlation: the scale lives in `Lambda`, there is no separate
`sigma_phy`, and the implied covariance is `Sigma_phy (x) A` with `Sigma_phy = Lambda Lambda'`.
The v1 follows R, so the parameters are `[beta; pack_lambda(Lambda)]` and the compared summaries
are `loglik`, `beta` and `Sigma_phy`. The S1 proof is not modified or reused.

## Estimator

Joint Laplace over the root-dropped augmented tree nodes, with the same sparse precision `Q`
as the Gaussian twin (`_phylo_latent_tree_precision`, polytomies and R's tree refusals):
`log p(Y) ~= q(g_hat) + (K/2) logdet Q - (1/2) logdet H`, `H = Q (x) I_K + data Fisher blocks`
(exact Hessian, log link canonical). Newton with step halving finds `g_hat` from zero; a
non-converged mode returns `-Inf`, as in the S1 proof. A step is accepted when
`q1 >= q0 - 1e-12 * (1 + |q0|)`, because at the mode a Newton step changes `q` by less than its
rounding error and a strict test can refuse every halving (refs #1658). Outer optimiser: L-BFGS with
finite-difference gradients (CHOLMOD blocks ForwardDiff), as `fit_phylo_latent_gllvm`. By default it
runs from two starts, because `Lambda = 0` is always a stationary point and lower optima exist: the
fixed start alone ended there or at a lower optimum on some simulated data sets. Two starts make
this rarer but do not remove it (after-task note of 2026-12-22, section 10).

## Scope fences (v1)

Poisson, log link; `tree` only (no `vcv` / `A` / `Ainv`); no `X`, `X_lv`, offsets, weights or
masks; no unique term; no standard errors or `confint`; no bridge route. Rank 2 was compared with
polished gllvmTMB fits on simulated data of true rank 2 with repeated observations per species
(after-task note of 2026-12-22); rank above 2 was not exercised.

## Evidence

Scorecard data (40 species, 4 traits, `phylo_pois.csv`, seed 301), gllvmTMB 0.9.0:
`|dlogLik| = 1.4e-8` (-310.140336), max `|dbeta| = 7e-6`, max `|dSigma_phy| = 2.5e-5`.
Dense tip-level Laplace agrees to 1e-7 (K = 1 and 2), and `Lambda = 0` reduces to independent
Poisson. Test: `test/auto/test_phylo_latent_poisson.jl`; fixtures in `test/fixtures/`.
