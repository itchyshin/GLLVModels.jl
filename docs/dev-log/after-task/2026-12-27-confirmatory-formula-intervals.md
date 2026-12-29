# Confirmatory Gaussian loading intervals through the formula interface

## 1. Goal

Match the pinned R loading interval and reliability reports for the
checked wide and long confirmatory Gaussian formula fits.

## 2. Implemented

Ordinary `loading_ci(fit)` reuses the Wald table. An explicit profile
method returns raw loading bounds from the 11 sampled points. The
formula fit accepts `se = false` for these reports, which removes
Wald uncertainty and selects the fallback profile grid.
`flag_unreliable_loadings(fit)` reads the same interval table.

## 3a. Decisions and Rejected Alternatives

Explicit numeric pins and implicit structural zeros have different
flags even if the fitted value and point bounds are identical.
Only the explicit pin is excluded from the null-region flag.
The profile sampler starts at the fitted information when usable.
Without it, wider sample spacing changes the interpolation.
Find the first outside point on each side of the sampled minimum.
If its immediate inner neighbor failed, leave that bound missing.

## 4. Files Touched

The confirmatory formula wrapper, existing named loading table,
paired scripts, native test, report ledger, README and both interval
help pages. The parity guide shows the two layouts.

## 5. Checks Run

962 paired, five crossing controls, 85 clean guide checks,
114 adjacent profile checks and 114 matrix interval checks passed.
The largest numeric difference in the focused interval and flag tables
was 5.41e-8. The clean guide ran both layouts and the skipped-SE query.
The maximum numeric gap across its five tables was 2.34e-7.
The exact local site audited 39 Julia pages, 25 navigation targets
and the existing 369-page R candidate.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The two-axis control holds the fit constant while changing the
status of the zero in row one of axis two. A failed inner refit
makes the first outside point unusable even when a farther pair
would interpolate. The skipped-SE fit retains the same likelihood
and loadings but produces a different profile grid.

## 7a. Issue Ledger

Added cases for the loading interval and reliability exports.
Both were already in the inventory. The ledger now has 990 cases
covering 190 of 284 keys. Deleting an export or an S3 registration
still fails the inventory check.

## 8. Consistency Audit

Exact source examples ran with R unavailable from the Julia PATH.
Checked wide and long report keys, finite values, missing fields,
warning, first crossing and rejected standardized profiles.
The rendered guide and derived reference link to the two layouts.

## 9. What Did Not Go Smoothly

The derived reference still said that confirmatory profile intervals
were refused. The page now distinguishes the formula report from
the matrix call. The site was rebuilt with that correction.

## 10. Known Residuals

The checked workflow uses centered, complete, unweighted Gaussian
data and one ordinary unit loading block. The uncertainty switch is
for the loading reports. The broader parity and full package tests
remain open. Known sampling covariance is the next public fit check.

## 11. Team Learning

A structural zero is part of the fitted coordinate system. Keep
the supplied pin matrix when a report needs to distinguish that
zero from a user's explicit value. Preserve missing bounds when
the sampled point needed for interpolation is unavailable.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: both layouts, raw Wald and profile, skipped curvature,
explicit and implicit zeros, null overlap and failed first crossing.

## 12. Cross-Product Coverage

Checked the confirmatory ordinary Gaussian formula fit and existing
matrix loading intervals used by the native callers.

Does NOT cover other likelihoods, covariance tiers, general
uncertainty controls, or post-fit row order on long predictions.
