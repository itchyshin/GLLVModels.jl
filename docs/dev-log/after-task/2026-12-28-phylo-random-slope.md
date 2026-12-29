# Gaussian phylogenetic intercept and slope parity

## 1. Goal

Fit and inspect a Gaussian phylogenetic intercept and slope through ordinary
R and Julia calls. Check the existing legacy R phylogenetic spelling on both
data layouts.

## 2. Implemented

The ordinary Julia formula accepts a rank-one intercept and slope on a labelled
tree. It fits one loading vector per field and stores the measured long rows.
`extract_Sigma(fit; level = :phy_slope)` returns two named covariance matrices
with their loading vectors. The measured input cells retain their typed response
order before labels are displayed. An omitted unit selector resolves to the
ordinary long-data default.

## 3a. Decisions and Rejected Alternatives

Keep the tree projection and the measured rows separate from the internal
array used by the Gaussian fitter. A slope can vary within a unit or across
its responses. The matched example therefore uses the original long data.
Use `se = false` explicitly for this checked dense Gaussian ML route.

## 4. Files Touched

`src/r_api_kernel_formula.jl` dispatches the new route.
`src/r_api_phylo_slope.jl` implements the fit and report.
The paired scripts are in `tools/r_oracle/phylo_slope_public.{R,jl}`.
The structured dependence guide includes both calls and downloadable inputs.
`tools/r_oracle/phylo_rr_alias.R` checks legacy R forwarding.

## 5. Checks Run

Julia passed 56 focused checks. The 720-row fit's log likelihood was
-316.59094441725017 in Julia and -316.59094441752666 in pinned R.
Maximum covariance differences were 4.79e-7 for the intercept and 2.80e-7
for the slope. Both clean guide runs printed the same 18 rounded entries.
The two 256-measurement legacy R alias fits matched their modern counterparts.
The corresponding paired Julia fixture already passed 306 checks.

The strict Julia site passed 39 pages and 25 navigation targets. The slope guide and both downloadable inputs were verified on the rendered site.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226, base
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 with local changes.

## 6. Tests of the Tests

Reversing rows checks that the model frame follows the measured input order.
Replacing text keys with 2, 10 and 11 detects sorting by displayed text.
The crossed-unit control fails if fitting accidentally substitutes the
phylogenetic group for the omitted unit selector. Independent Gaussian
factorization verified the pinned R likelihood at its fitted point.

## 7a. Issue Ledger

The inventory has 1,219 scoped cases on 270 of 284 pinned keys.
The deletion controls fail on either a missing export or S3 method.
Full package-suite verification is tracked separately.

## 8. Consistency Audit

The guide supplies the tree inside each formula. That removes the deprecation
message emitted by R's top-level tree argument. The standalone legacy test
still checks both messages on the first use and their absence later.
An independent code review checked parameter packing, part selection and the
candidate's separation from open PRs #2277, #2288 and #2294.

## 9. What Did Not Go Smoothly

The first staged fit sorted stringified response keys and substituted the tree
group when the unit argument was omitted. The focused rerun corrected both
and kept the same fit on the original data.

## 10. Known Residuals

Reported standard errors, higher ranks, structured partial responses,
precomputed phylogenetic matrices and more general slope formulas remain
open. The fitter requires distinguishable projected intercept and slope
kernels within each response. A nonzero predictor constant within one
response can fail that requirement even when the broader R model fits.

## 11. Team Learning

Check marginal likelihood, reported covariance, inherited design refusals and
original row keys on separate assertions. The two rank-one loadings can have
opposite sign conventions while implying the same covariance.

Memory receipt: D-392, D-394 and the local GLLVM AGENT_LOG entry.
Golden Set: 720 measured rows, two covariance axes, typed numeric labels,
crossed-unit refusal, tree placement and two legacy R messages.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to arbitrary phylogenetic slopes,
SPDE slopes, the R-only setup helper, or DRM.
