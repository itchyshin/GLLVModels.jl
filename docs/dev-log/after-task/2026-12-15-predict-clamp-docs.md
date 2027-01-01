# After Task: predict docstrings state the eta clamp

## Goal

Decision Q-F18-2 (Shinichi, 15 Dec): keep the clamp of eta to [-30, 30] in the
response-scale output of `predict` and say so in the docstrings.

## Implemented

One sentence, with the same wording, added to the docstring of every `predict`
method whose code clamps (read method by method): the four clamping methods in
`src/postfit.jl` (Exponential, Tweedie, two `GllvmCovFit`), plus the SPDE latent
`predict` and `predict_spatial`, row effect, row random, constrained ordination,
fourth corner, RRR, species covariates, quadratic, grouped NB2 (two), Beta-binomial
(three), COM-Poisson and ordered Beta. One note in `docs/src/gllvmtmb-parity.md`.

## Mathematical Contract

No change.

## Files Changed

Docstrings in 13 `src/` files, `docs/src/gllvmtmb-parity.md`, `news/`, this report.
No code, test, or `.github/` edit.

## Tests Added

None (documentation only).

## Benchmark Numbers

N/A.

## R-Parity Verdict

Parity: unchanged. gllvmTMB returns the unclamped inverse link, so values differ
only where |eta| > 30.

## JET / Allocs / Aqua Verdicts

Not run beyond the targeted Aqua file; no code change.

## Checks Run

`using GLLVModels` loads on Julia 1.12.6; the new sentence is present in the
rendered `predict` docs. Targeted tests: see the PR body.

## Consistency Audit

The row said every `predict` method in `src/postfit.jl` clamps. It does not: the
Binomial, Poisson (Laplace and AGHQ), NB2, NB1, GP1, Beta, Gamma, ordinal, Gaussian,
two-part, zero-inflated, Beta-hurdle, Mixed and the grouped Beta/Gamma/NB1 methods
apply the inverse link to unclamped eta. Those docstrings are not edited. The
Exponential method has a code comment claiming it matches "the other predict
methods"; left as is.

## GitHub Issue Maintenance

None.

## What Did Not Go Smoothly

Draft PR 1905 changes the clamp to skip the identity link in seven of these methods
(code lines only). After it merges, the sentence is still true but the identity link
is no longer clamped there.
