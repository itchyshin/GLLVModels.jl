# Replay a fitted Gaussian prior-table model

## 1. Goal

Extend the ordinary Julia replay workflow to a matched R Gaussian
prior-table fit without changing established fitting defaults.

## 2. Implemented

A long Gaussian prior-table fit with `keep_data = true` saves its
formula, data, selectors and fitting options. `update` can replay the
same fit or replace the data or formula while retaining the priors.
With `evaluate = false` it returns an executable Julia expression.

## 3a. Decisions and Rejected Alternatives

The Julia fit uses the existing opt-in for training data retention.
The two packages still use their own coefficient labels. R's
`responsea` and Julia's `a::(Intercept)` select the same intercept
in the matched fixtures. The Gaussian prior route remains
intercept-only with a shared residual SD.

## 4. Files Touched

The retention and replay are in `src/formula.jl` and `src/r_api.jl`.
The Julia guide, API help and paired Gaussian tutorials describe
replay. The matched checks live in `tools/r_oracle/prior_replay.R`
and `tools/r_oracle/prior_replay.jl`. The standard-error comparisons live under `tools/r_oracle/delayed_se.*`.

## 5. Checks Run

Pinned R gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96` and the R naming candidate
wrote identical comparison tables. The 22 Julia assertions passed.
Both tutorials ran and rendered and printed a revised penalized
objective of 260.53199396. Both inventory deletion controls passed.
The native formula and temporal checks passed 65 assertions, and
the native steep-prior regression passed 22. The strict local Julia
site passed six source hashes, 39 rendered pages and 25 navigation
targets.

## 6. Tests of the Tests

The fixtures reorder the replacement rows and change the measured
values. Replaying the original data reproduces the original fit.
Changing the formula's left-hand side uses the other measurement
column. Mutating the original input or a returned expression leaves
a later replay intact. Ordinary fits and older calls that omitted
data retention exercise the refusal path.

## 7a. Issue Ledger

The active goal has 181 scoped cases spanning 36 of 284 pinned keys.
The remaining 248 keys have no scoped case. Cases with partial
support or unapproved differences stay open.

## 8. Consistency Audit

Fixed effects, residual SD, data log likelihood, the two penalties,
and the penalized objective agree to within 1.69e-6 across the
original, replacement-data and replacement-formula fixtures. The data
log likelihood at the penalized fit was checked separately from the
optimization objective. All three matched fits converged in both
languages. R's eager and delayed fixed-effect covariance are
identical. Six Julia checks match those fixed-effect standard errors
through the existing explicit-data method, with a largest gap of
5.87e-7. R refuses the delayed calculation when the TMB object is absent.

## 9. What Did Not Go Smoothly

The first comparison assumed whole-struct equality for the Julia
convergence record and used rank zero for an ordinary Gaussian
negative control. Comparing the convergence verdict and fitting an
ordinary rank-one model exercises the intended behavior.

## 10. Known Residuals

Other prior families, additional R update overrides and a Julia
standard_errors call on the fitted object alone remain open.
The full package suites and final full-inventory site checks remain
open. The final R site was previously rendered locally. This change
updates the paired R tutorial and leaves the R package API in place.

## 11. Team Learning

The 30-topic Jev pilot for broad boundaries agreed with 20 manual
labels. The narrower fitted-model eligibility question agreed with
30 fresh labels out of 30. The next batch screened 72 open public help
topics and flagged 14. Reviewing flagged and uncertain items and
sampling confident negatives uncovered missed cases, including
missing-predictor imputation. The three runs cost $0.006172 in the
shared ledger. Net review time saved was not measured.

Memory receipt: D-392 and D-377. Golden Set: matched prior effects,
measured replacement rows, executable saved calls and refusal coverage.

## 12. Cross-Product Coverage

The result covers the saved long Gaussian intercept-only fit with a
Normal mean prior and a Gamma prior on the natural residual SD.

`does NOT cover`

Other prior families and formula structures, optimizer or control
overrides, or exact R object metadata and returned-call representation.
