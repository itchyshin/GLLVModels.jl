# Retained grouped-binomial training data

## 1. Goal

Recover the fitted training frame, fixed-effect design and terms for
ordinary binomial fits in wide and long data, including paired counts.

## 2. Implemented

The retained fit records how the formula supplies the counts. Native
frames expose successes and failures in separate columns. A long
formula that subtracts successes from the trial total keeps the
original totals and the subtraction in its fitted terms. The pinned R
view returns a two-column matrix of successes and failures.
Single-outcome Bernoulli frames use a scalar outcome.

## 3a. Decisions and Rejected Alternatives

Reuse the retained Poisson row-order and intercept-design code. Select
the response shape from the formula. A trial matrix alone is
insufficient because the wide Bernoulli and grouped-binomial fitters
both store it. Julia keeps separate native columns so the long formula
can be reconstructed from the returned frame.

## 4. Files Touched

- `src/r_api_count_missing.jl`, `src/r_api.jl`, and `src/formula.jl`
- `tools/r_oracle/binomial_training_frame.R` and
  `tools/r_oracle/binomial_training_frame.jl`
- `docs/src/gllvmtmb-parity.md`, the local check log, and the acceptance
  and inventory ledgers

## 5. Checks Run

Pinned gllvmTMB at `217a2e6b3408e050da44018af4387ef4a8a3dc96` and
the R naming candidate produced 59 byte-identical files in eleven
cases. The grouped frame and indicator design have 353 measured
rows. The Bernoulli cases have 355. The R runtime pin matched 297
source files and the installed shared library.

Julia 1.13.5 passed 227 focused checks, 767 retained-family checks
and 89 Poisson checks. Evaluating the fitted subtraction term against
the native frame recovered all 353 successes and failures in the
R-style matrix. The exact guide fits ran in clean R and Julia
sessions. Their log likelihoods agree within 1.41e-9.

The local Julia site passed 39 pages, 26 navigation targets and 679
input hashes. The grouped-binomial guide and all three help entries
appear in the rendered build. The retained R site still matches 382
source inputs and 369 pages. The receipts are in
`../gllvm-runtime/binomial-training-frame-1229/`.

## 6. Tests of the Tests

The reversed wide response columns and independently shuffled wide
units and long rows check both fitted axes. An asymmetric count mask
distinguishes missing success from missing failure. A measured zero
success or failure with positive trials stays in the frame. The
zero-total control checks the existing wide and long admission
rules separately. The trial-total formula gives the same R response
matrix as explicit failures and keeps totals in the native Julia frame.

## 7a. Issue Ledger

This extends the existing frame, matrix and terms registration cases.
TF3 and TD3 remain open for the other model classes and richer designs.

## 8. Consistency Audit

The paired fit uses the observed-likelihood mask that R applies in
its own training-frame method. The fitted design matches R entry by
entry. The scalar Poisson alignment and the count-retention routes
have separate regression checks.

## 9. What Did Not Go Smoothly

One guide runner required exact floating-point equality across
two input layouts. The revised runner uses an absolute likelihood
tolerance of 1e-9. Review caught the derived-failures formula before
closeout. The first implementation would have labelled computed
failures as trial totals in the native frame. The new paired case
checks the raw totals and the fitted expression separately. The wide
R frame labels are built from their fitted names, since Julia's
expression printer quotes the synthetic dot-prefixed names. The
combined Julia driver loaded both packages' `terms` exports, making
the call ambiguous. The Poisson oracle ran in its own process.

## 10. Known Residuals

Broader fixed predictor frames, output labels for unusual formula
names and full-suite verification of the integrated candidate remain
open.

## 11. Team Learning

A post-fit count report needs the fitted formula as well as the
retained trial counts. R dropped rows can also have recycled row
names. Use the stored likelihood mask and measured keys to verify
which rows the report actually represents. ReproGraph was used to
reuse the prior R site and verify its current inputs. D-392 and the
path-specific lane preflight established the API and ownership scope.

## 12. Cross-Product Coverage

This checkpoint covers the tested ordinary retained binomial
intercept designs and the existing Poisson regression. The label `does NOT cover` applies to variational reports, weighted
training data, covariate effects, and confidence interval calibration.
