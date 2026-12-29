# Point covariance tables and reference comparisons

## 1. Goal

Verify ordinary Julia point covariance reports and comparisons against pinned R.

## 2. Implemented

The ordinary Julia `extract_Sigma_table` returns labeled point entries with
matrix indices, covariance components, and the interval status fields. This
checkpoint covers one-tier wide Gaussian fits and the masked grouped
Beta-logit fit. The grouped Beta matrix extractor reuses the fitted
link-scale residual covariance.

The ordinary Julia `compare_Sigma_table` accepts a supported fit or its rows.
It matches reference values by response name, then reports the signed and
absolute error and whether the cell has a reference value.

## 3a. Decisions and Rejected Alternatives

Gaussian covariance reports use the existing fitted matrix extractor.
The Beta total can include the fitted link-residual diagonal. The explicit
`link_residual = :none` selects just the loading covariance. Unique reports
return diagonal entries and correlation reports use the total covariance.

R's historical `extract_Sigma_B` and `extract_Sigma_W` wrappers remain
assigned to open PR #2113 at `ca3c9b27c1194a6dcef3d61aaf6086cf535ff4be`.
The new tables use the canonical matrix path.

## 4. Files Touched

The methods live in `src/r_api_sigma_table.jl` and are loaded with the existing
bridge extractors. The R and Julia fixtures are
`tools/r_oracle/bridge_sigma_table.R` and `.jl`. The README, Julia API
reference and parity guide link the paired covariance comparison.

## 5. Checks Run

Both R builds produced 39 byte-identical point and comparison fixtures.
The ordinary Julia suite passed 1,005 assertions. It checked native R/TMB
Gaussian fits with and without a unique diagonal and the masked Beta-logit
fit through actual JuliaCall. The existing Gaussian and Beta regression
suites passed another 207 assertions. The two-level Gaussian companion
fixture passed six checks on one row per record. Both fits converged.
The likelihood gap was 7.92e-10, and the largest ICC gap was 2.40e-6.
The R Wald report and the Julia vector agree on the point estimates.

The exact paired example ran in both languages, with R absent from the Julia
process's search path. It rendered both HTML files. The comparison matched all
columns and 12 ordered response pairs. The largest fitted entry difference
was 1.48e-6, and the reference values matched exactly.

The local Julia site verified 38 source hashes, 39 HTML pages, and 25
navigation targets. The new guide and API links and the existing R reference
pages for the covariance table and its comparison passed.

Clean R was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The reference matrix reverses the response axes and gives each label a
different diagonal. The test checks all six entry selections, column order,
signed errors, no fitted within-unit tier, and missing reference cells.
Invalid shapes and labels trigger separate checks. The table path is
quiet on shared-only Gaussian fits.

## 7a. Issue Ledger

Ten cases bring the ledger to 744 scoped cases across 127 of 284 keys.
Both deletion controls passed. The point covariance table and truth
comparison, point ICC and point repeatability gained tested scopes.
Another 157 keys have no scoped case.

## 8. Consistency Audit

The table uses the same covariance as the matrix accessor. The supported
comparisons work by response name and preserve fitted column-first ordering.
The Julia guide uses ordinary public calls and the preferred response naming.

## 9. What Did Not Go Smoothly

The first paired run exposed repeated covariance advisory messages in Julia.
Table extraction now suppresses those messages on that path. The existing
Gaussian matrix call still emits its advisory message.

The new comparison initially shared an export line with PR #2113. Its
declaration now lives next to its own implementation. The local site
build was restarted against that source.

## 10. Known Residuals

Report display and table-level notes have separate R behavior. Bootstrap and
interval rows, additional fitted tiers and further fit classes need their own
tests. The historical list reports stay with their existing PR.

A separate masked Beta pilot found that native R reports point communalities
from the shared and total diagonal ratio. Its values with link residuals
ranged from 0.174 to 0.677. Without link residuals, all four values are one.
Pinned R refuses its Julia-engine object in the same public helper.
On a separate repeated Gaussian fit, pinned R included an estimated
observation variance of 1.045 in its within-unit ICC denominator.
Excluding it changed the largest ICC by 0.320. The Wald report and the ICC
accessor returned the same point estimates on that fit.

## 11. Team Learning

Use unequal, permuted reference diagonals when checking name alignment.
A symmetric identity reference can pass under a wrong axis order.

Memory receipt: D-392 and the canonical point covariance verification receipt.
Golden Set: both Gaussian diagonal variants, masked grouped Beta, all six
entry selectors, permuted truth and a missing reference entry.

## 12. Cross-Product Coverage

Point tables and reference comparisons for the two one-tier Gaussian fits
and the masked one-tier Beta-logit fit. Point ICC and repeatability on the
checked two-tier Gaussian fit with one row per record.

`does NOT cover`

Historical covariance lists, bootstrap or interval reports, table display
or notes, and within-unit or further fitted tier reports.
