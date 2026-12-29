# Missing-response reports for four fitted response types

## 1. Goal

Match pinned R's missing-response reports for NB1, Bernoulli,
grouped binomial and Gamma in wide and long ordinary formula fits.

## 2. Implemented

The ordinary Julia `gllvm` call retains the fitted response grid when
given `keep_data = true`. The shared report maps each unmeasured cell
to its input row and model row. Predictions use expected counts for
NB1, success probabilities for binomial, and expected measurements
for Gamma. The fit keeps observed zeros and missing responses distinct.

Binomial pairs use the same success and trial parser in both layouts.
If either component is blank, that cell is unmeasured. A wide pair
of two zeros is also unmeasured. The long grouped formula refuses
a fully measured pair with zero total trials, matching pinned R.

## 3a. Decisions and Rejected Alternatives

The explicit retention route wraps the existing fits and retains
the binomial trial matrix. The ordinary wide calls continue to
return their previous types. Gamma keeps a shared shape by default
in Julia. Use `disp_group = :species` to fit the R model with one
shape per response. NB1 estimates a separate dispersion for each
response on the checked default.

## 4. Files Touched

The public formula entry points are in `src/formula.jl` and
`src/r_api.jl`. The retained fit and reports are in
`src/r_api_count_missing.jl`. The paired fixture runners are
`tools/r_oracle/retained_response_families.R` and
`tools/r_oracle/retained_response_families.jl`. The parity guide uses
the existing grouped-binomial data and shows both layouts, with
instructions for NB1 and Gamma.

## 5. Checks Run

All 767 paired and native Julia checks passed. The two pinned and
naming-candidate R fixture trees match byte for byte. Across the 32
paired cases, the tests preserve both fitted degrees of freedom and
the count of measured responses.

Both exact grouped-binomial examples ran in clean sessions. Julia ran
without R or Rscript on its PATH. The 118 measured cells and the two
missing-cell probabilities match, the latter within 3e-9.

The Julia site rendered 39 pages and passed all 25 navigation checks.
The local NB1 and Gamma notes and the grouped-binomial guide rendered
with the verified downloadable input. The unchanged 369-page local R
naming candidate passed its existing audit.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The paired checks compare likelihood, degrees of freedom, measured
count, fitted dispersion, row keys and both prediction scales.
Tests vary the binomial trial count and mask each side of a pair
separately. A measured zero success still contributes likelihood
when its trial count is positive. Both tested response policies
refuse missing-response standard errors.

## 7a. Issue Ledger

Added eight scoped fit and prediction cases. Both inventory deletion
controls passed. The ledger now has 951 cases across 178 of 284 keys.

## 8. Consistency Audit

The retained binomial residual view masks unmeasured cells. The
fit and prediction logic both use the fitted trial matrix. Legacy
wide coefficient and likelihood values match the new fit under the
same explicit model. The site documents shared Gamma separately.
All 480 retained Poisson and NB2 regressions passed.

## 9. What Did Not Go Smoothly

The first Bernoulli Pearson residual check exposed finite residuals
at masked cells. The native method used the mask for mode estimation
but still formed a residual at each rectangular position. The new
retained view marks those cells as unavailable, and existing native
calls preserve their previous behavior.

## 10. Known Residuals

The paired evidence covers ordinary unweighted intercept models
at ranks zero and one. Further methods and structured fits remain
open. Both full Julia suites remain pending.

## 11. Team Learning

Keep the measured mask, binomial denominators and reported
probabilities independent. Variable trial counts can change the
conditional fit without changing the quantity shown by prediction.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: wide, shuffled long, both ranks and response policies,
asymmetric missing pairs, zero trials and measured zero successes.

## 12. Cross-Product Coverage

This tranche covers missing-response points, likelihood and
dispersion checks for the tested families, plus the measured mask
on the retained post-fit reports.

`does NOT cover`

Weighted, offset, structured, variational or AGHQ missing responses,
or uncertainty intervals for these response families.
