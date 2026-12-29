# Variational Bernoulli summaries and latent scores

## 1. Goal

Provide the ordinary post-fit calls supported by pinned R on the complete,
wide rank-one Bernoulli Gauss–Hermite fit.

## 2. Implemented

Use `summary(va; format = :table)` for point estimates and
`extract_ordination(va)` for scores and loadings. `getLV(va; se = true)`
returns posterior means and conditional posterior SDs. The score and
loading accessors preserve the input row order. Coefficients, fitted
values, residuals, prediction, deviance, residual degrees of freedom and
weights refuse through their ordinary Julia names.

## 3a. Decisions and Rejected Alternatives

The summary keeps its short default. Its explicit table reports the Julia
optimizer verdict alongside the objective header. The R health status is
a separate field. The labelled matrix uses the training IDs by default.
The explicit R matrix format reproduces the positional R names.

## 4. Files Touched

The fitted state and dispatch live in `src/r_api_fit_display.jl`.
The exact R and Julia checks are `tools/r_oracle/variational_postfit.R`
and `tools/r_oracle/variational_postfit.jl`. The public reference and
the paired parity guide document the fitted point estimates and score SDs.

## 5. Checks Run

Pinned R was `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The Julia base
was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`. All 72 focused checks
passed. All 198 adjacent checks passed, including 100 legacy variational tests.
Absolute differences after sign alignment were 3.27e-6 for
scores, 2.78e-6 for loadings and 2.82e-6 for posterior SDs. The exact
tutorials ran in separate sessions and rendered. Their largest
difference was 2.78e-6. The strict Julia site passed checks on seven
source hashes, 39 pages, 25 navigation targets and the exact variational
method signatures. The existing R pkgdown reference pages were checked.

## 6. Tests of the Tests

A reversed set of training unit IDs verifies source order and detects
accidental sorting. The checks separately compare positional R row names
and actual Julia IDs. A constant posterior SD probe exercises the refusal.
Changing an extracted matrix leaves subsequent reads of the fitted state
intact.

## 7a. Issue Ledger

Fourteen new cases bring the ledger to 374 cases across 105 of 284
pinned entries. There are 179 entries without a scoped check. Removing
a pinned export or S3 method still fails the inventory check.

## 8. Consistency Audit

The same latent sign aligns means and loadings. The posterior SDs use
the retained variational covariance conditional on the fitted model
parameters. The returned uncertainty is labelled uncalibrated.

## 9. What Did Not Go Smoothly

Pinned R's local compiler was missing from the first process path. The
rerun used the established local R environment and compiled-template
cache. The actual R fit and both tutorials then ran.

## 10. Known Residuals

The public route still covers complete rank-one Bernoulli fits. A scratch
R check confirmed that wide grouped counts work. Missing grouped cells
need the explicit include policy. The default drop policy refuses the
resulting ragged design. R reported 480 nominal cells after retaining
two masked positions. The grouped, masked, rank-two covariance and
VA-Wald paths stay open.

The existing Julia solver with the wide count materializer passed 22
scratch checks on those grouped shapes, including mixed trials, zero
trials and an entirely unmeasured unit. The largest ELBO difference
was 5.44e-9. The unmeasured unit retained its prior mean and variance.

## 11. Team Learning

The DRM lane shared why a raw solver code and a public convergence
verdict need separate evidence. GLLVM sent the check that posterior SD
can have the expected dimensions while carrying no variation across
units.

Memory receipt: D-392 and the GLLVM variational post-fit agent log.
Golden Set: an unrotated score and loading pair, conditional posterior
SD, measured and positional labels, and seven unsupported calls.

## 12. Cross-Product Coverage

The tested class uses binary data, rank one and seven Gauss–Hermite
nodes. Positive and refusal checks cover both latent tiers, three
ordination components, common summary fields, the point parameter
table and the conditional SD. Prediction and likelihood inference keep
their own inventory rows.

`does NOT cover`

Public grouped, masked or higher-rank variational fitting, VA-Wald
intervals or final two-site acceptance.
