# Numeric Wald intervals for Gaussian phylogenetic signal

Pinned gllvmTMB `217a2e6b3408e050da44018af4387ef4a8a3dc96` implements
the public interval in `R/profile-derived.R` with the numeric Wald
worker in `R/phylo-signal-ci.R`. In a replicated model with
`phylo_indep` and `indep` at the same cluster, the independent
phylogenetic variances occupy the diagonal of the packed phylogenetic
loading block. The public profile request uses the numeric Wald path
on this representation.

Let `a` and `b` be the fitted log standard deviations of the phylogenetic
and ordinary cluster effects for a response. On the checked
unit-diagonal kernel the signal is `logistic(2(a-b))`. The observation
residual remains in the fitted likelihood and outside the ratio.
For logit signal the gradient has entries 2 and -2 at the two
fitted coordinates. A solve with the full observed-information
Cholesky factor propagates the nuisance-parameter covariance.
The response-scale limits back-transform the link interval.
At the R boundary cutoff, the interval instead clips the
response-scale delta interval to [0,1].

The existing Gaussian fitter accepts the kernel and identity
cluster sources. The new formula path resolves both through the
same measured grouping and reuses this likelihood. The interval
requires retained complete measurements and positive-definite
curvature. The exact paired check covers the estimable interior;
coverage, singular information and other kernel scales remain open.

A separate pinned pilot used folded `phylo_latent(..., unique=TRUE)`
with an ordinary diagonal. Its profile contrast omitted the
phylogenetic loading contribution. The checked response had a
diagonal profile value of 2.68674e-7 and a full signal of 0.890403.
The implementation here scopes the interval to two diagonal sources.
