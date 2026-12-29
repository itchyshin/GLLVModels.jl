# Fixed-effect inference from retained count fits

## 1. Goal

Use ordinary covariance, standard-error and interval calls on retained
Poisson and grouped-binomial fits.

## 2. Implemented

The ordinary methods pass the stored response matrix and measured
mask to the existing inference routines. Grouped binomial also
passes its saved trial totals. The default covariance and SE
reports follow the fitted response intercepts. An explicit
`parm = nothing` on those two calls requests the full native
working-scale parameters.

## 3a. Decisions and Rejected Alternatives

For intervals the Julia default remains Wald. The paired R example
requests Wald explicitly because its fixed-effect default is profile.
Both Julia and R fixed-effect spellings are accepted for the checked
interval rows. The named matrix format exposes the fitted design
labels. The established positional Julia inference calls remain
available for supplied matrices.

## 4. Files Touched

The retained methods are in `src/r_api_count_missing.jl`, the
paired oracle is `tools/r_oracle/retained_wald.{R,jl}`, and the native
regression is `test/auto/test_retained_latent_scores.jl`. The reader
examples are in `docs/src/gllvmtmb-parity.md` and linked from README.

## 5. Checks Run

The exact R source pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The pinned and naming runtimes returned eight byte-identical
reference files. The retained long fits cover 355 measured Poisson
counts and 353 measured grouped-binomial pairs. Julia passed 79
paired and 38 native checks. Covariance, correlation and Wald
output were compared with the existing positional methods and
the R reference.

Clean R and Julia sessions ran both copied examples in wide and
long form. The largest absolute gaps were 1.90e-9 in likelihood,
9.90e-8 in covariance, and 4.91e-6 in interval bounds. The strict
Julia site verified 39 pages, 26 navigation routes and 679 exact
input hashes. The retained R site matches 382 inputs and 369 pages.
The ledger deletion controls passed. Receipts are in
`../gllvm-runtime/retained-wald-1229/`.

## 6. Tests of the Tests

The measured count and response masks are checked before fitting
inference. The grouped data vary the trial totals and include
partly unmeasured pairs. Tests check covariance keys and all entries,
the fixed SE, the two interval bounds and the numbered selector's
ordering and deduplication. A caller-supplied mask or trial matrix
is refused because the estimator uses the retained training data.

## 7a. Issue Ledger

The pinned S3 covariance and interval registrations gain scoped
retained-count cases. Julia's `stderror` follows the same coefficient
block. Pinned R's corresponding numbers come from its fixed
covariance. The raw fit and integrated-source PR files retain
their existing ownership.

## 8. Consistency Audit

The R and Julia fixed effects follow the fitted response order.
Both axes of the covariance matrix use that order. Working-scale
Julia labels and R's indexed fixed selectors resolve to the same
positions. The data adapter keeps a positive trial total at measured
binomial pairs and applies the fitted cell mask.

## 9. What Did Not Go Smoothly

Byte-level comparisons of mirrored covariance entries found a gap
of 8.68e-19 in R's reported matrix. The cross-engine checks compare
the numeric entries within the fixture tolerance and verify both
axes' labels exactly.

## 10. Known Residuals

The paired fixtures qualify healthy ordinary Laplace Wald inference.
Pinned R refuses both requests when fitting skipped its covariance.
That refusal and unhealthy-fit R reports stay outside the checked
Julia contract. Other selectors, profile intervals, and model
classes require their own paired evidence.

## 11. Team Learning

Match the intended coefficient block before comparing covariance.
Carry original trial counts into inference and test the measured mask.
Check format, method, and model admission independently.

## 12. Cross-Product Coverage

The label `does NOT cover` applies to broad R profile inference,
skipped covariance, untested fit classes and DRM behavior.
