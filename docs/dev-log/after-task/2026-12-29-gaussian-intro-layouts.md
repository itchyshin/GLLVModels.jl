# Runnable wide and long tutorial examples

## 1. Goal

Put both usable data layouts together for the first Gaussian example, the
three positive-response examples, and the R article on GBIF-style records.

## 2. Implemented

The first Gaussian guide loads one downloadable table and shows the wide fit
followed by its long fit, with profile intervals for the same intercept.
The exponential, truncated Poisson and lognormal examples gain long calls
beside their existing wide calls. The R article puts species counts in
columns while keeping cell-level covariates and the effort offset.

## 3a. Decisions and Rejected Alternatives

Keep the Gaussian example's shared observation variance, one latent axis
and three response intercepts. For the ordinary Julia long fit, pass the
response matrix to the profile calculation and show its native result.
The GBIF article retains the long fit for its diagnostic figures and
shows the fitted variance boundary in both layouts.

## 4. Files Touched

Updated the Julia parity guide and response families page, the R GBIF
article, this report, the Julia layout gate and engineering logs.
The copied examples, runs, rendered HTML and comparisons are in the
local `gllvm-runtime` evidence directories.

## 5. Checks Run

Both native R builds returned identical reports for the Gaussian and
positive-response examples. Julia passed five Gaussian assertions and
12 positive-family assertions. The Gaussian likelihood and profile
endpoint gaps were 2.13e-9 and 2.37e-5. The three positive-response fits
covered 584 measured cells. The largest fitted response gap was
5.35e-6. The Julia guide renders match the eight executed code blocks.

The R GBIF replay matched all 1,800 count, covariate and offset keys.
Its named fixed coefficients differed across layouts by at most
2.98e-6. The marginal covariance gap was 4.67e-6. The full article
rendered with its diagnostics, two slope figures and correlations. The
R article is local commit `26b3a502`.

## 6. Tests of the Tests

The Gaussian comparison checks the independently computed sample means.
The GBIF comparison also evaluates both layouts at shared coordinates,
where the objectives agree within 1.0e-11. The two fitted likelihoods
alone would not verify that the offset was preserved.

## 7a. Issue Ledger

Added documentation evidence for DOC97. The API keys and assigned work
are recorded in the existing parity inventory.

## 8. Consistency Audit

The two original Gaussian heading anchors and download location are
preserved. The R censoring example keeps a long table so each count and
its censor flag travel together. The positive-count conditional mean
and the untruncated Poisson rate remain distinct.

## 9. What Did Not Go Smoothly

The native Julia long Gaussian report refused the wide result-format
keyword. The initial cross-engine fixed-effect screen of 5e-6 also
flagged a 7.40e-6 deviation in R. Julia's fixed estimates agreed with
the closed-form Gaussian means within 4.45e-16.

## 10. Known Residuals

The GBIF fits report a boundary despite passing the raw optimizer and
Hessian checks. The final integrated suite and both site builds
remain pending.

## 11. Team Learning

Match measured keys, offsets and likelihood at a common coordinate
before attributing a layout discrepancy to optimizer termination.

## 12. Cross-Product Coverage

These native Gaussian and positive-family tutorials cover the checked
complete data. The R GBIF example covers one count stream with
cell-level predictors and exposure. This checkpoint does NOT cover R
JuliaCall, multiple observation processes, or interval calibration at a
variance boundary.
