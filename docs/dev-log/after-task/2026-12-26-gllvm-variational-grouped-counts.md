# Wide beta-binomial and zero-truncated Poisson variational fits

## 1. Goal

Use ordinary `gllvm` for the two pinned count models at latent
ranks one and two, with the same measured rows and unit posterior.

## 2. Implemented

`betabinomial()` accepts wide success and failure pairs and the
equivalent success and total-minus-success expression on the
explicit variational route. The point table shows one precision
per response. A response observed only in single trials keeps log
precision 1 because its likelihood provides no precision information.
`truncated_poisson()` fits positive counts without a dispersion
parameter. Both routes retain the full rank-two posterior covariance.

## 3a. Decisions and Rejected Alternatives

The fitting entry stays `gllvm` with `integration = :va`. The
beta-binomial route shares the checked trial parser with Binomial.
The zero-truncated Poisson route uses the same posterior solver
without adding any dispersion coordinate. Fit selectors and native
likelihood defaults stay available.

## 4. Files Touched

`src/va_grouped_counts.jl` implements the two conditional expectations.
The wide dispatch and fit help are in `src/r_api_fit_display.jl` and
`src/r_api.jl`. The paired oracle and native tests use the same scalar
tail checks. The paired guide, API reference and README link to the
two workflows. The math note lists the pinned R source.

## 5. Checks Run

Pinned R was `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The
Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Five paired fits passed 294 focused checks, with another 547
distinct neighboring regressions. The largest ELBO
difference was 1.24e-8. The largest difference in an estimated
beta-binomial precision was 2.29e-4. All four exact tutorial blocks
ran and rendered. The largest paired tutorial differences were
2.28e-5 for beta-binomial and 1.65e-6 for zero-truncated Poisson.
The strict Julia site verified 16 source hashes, 39 pages and
25 navigation targets, including both public API links. The
existing R family, variational and score reference pages were checked.

## 6. Tests of the Tests

The fixed-coordinate checks evaluate the objective at R's retained
model and posterior parameters before comparing independent fits.
The mask includes a zero-trial response cell and an unmeasured
unit. Measured ones enter the zero-truncated Poisson fit and measured
zeros are refused. High-precision values and automatic derivatives
test the beta-binomial log density and both of its scores at
extreme logits, including successes or failures of zero.

## 7a. Issue Ledger

Twenty-seven scoped cases bring the ledger to 501 verified cases
across 106 of 284 entries. There are 178 entries without scoped
checks. The export and S3 deletion controls still detect missing
inventory keys.

## 8. Consistency Audit

The fit table orders beta-binomial precisions by response, and
the guide converts them to the natural scale. Julia's default
score rows preserve unit IDs. The explicit positional view follows
pinned R. Fitted grid positions and observed-cell counts remain
separate. The zero-truncated Poisson summary has no scale row.

## 9. What Did Not Go Smoothly

Pinned R returned log precision `1.00000000000095` on the
single-trial response. The precision score is identically zero
there. The comparison now allows for the measured roundoff, and
the Julia fit retains the convention at its starting value.

## 10. Known Residuals

The full package suite and final two-site acceptance remain open.
The remaining variational families and fixed-effect Wald route
stay open. The paired count fits do not establish interval calibration.
The next truncated-NB2 probe matches the objective at the retained
R parameters, while one initial fixture missed the fitted-size
tolerance. A more informative pair of fits passed 34 checks. Both
results are retained for the next checkpoint.

## 11. Team Learning

Check the number of trials before interpreting a precision column.
A single-trial response can show a precise-looking number even
though the likelihood never updates it.

Memory receipt: D-392 and the GLLVM grouped count variational agent log.
Golden Set: both ranks, grouped and single trials, missing cells,
zero-trial cells, measured ones and the stable endpoint scores.

## 12. Cross-Product Coverage

Wide beta-binomial and zero-truncated Poisson variational fits
at ranks one and two, complete or masked data, fitted point
quantities and conditional score posteriors.

`does NOT cover`

Other variational families, fixed-effect VA-Wald, interval calibration
or full two-site acceptance.
