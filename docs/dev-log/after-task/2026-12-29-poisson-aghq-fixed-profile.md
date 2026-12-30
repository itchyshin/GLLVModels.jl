# Saved fixed-effect profiles for Poisson quadrature

## 1. Goal

Use the fitted response mask when requesting an ordinary fixed-effect
profile from a Poisson quadrature fit, and check the default and
endpoints against pinned R.

## 2. Implemented

The ordinary native profile call now delegates to the existing
quadrature interval method using the saved responses and mask.
Julia keeps the Wald default.

## 3a. Decisions and Rejected Alternatives

Keep each engine's existing endpoint algorithm and compare its
reported bounds against the same independently integrated likelihood.

## 4. Files Touched

The saved-data method is in `src/r_api.jl`. The confidence-interval guide,
README and paired oracle show the ordinary call in each language.

## 5. Checks Run

Both R builds returned byte-identical bounds and dense references.
All 24 focused Julia checks and 33 neighboring Wald checks passed.
At the fitted R coordinates the independent NLL differs from the
quadrature NLL by at most 4.77e-8. Julia's endpoints are within
6.39e-5 of the independently solved bounds. The largest difference
between a pinned R endpoint's deviance and the nominal cutoff is
0.00731. The paired guide rendered.

## 6. Tests of the Tests

Pinned R returns the same bounds when profile is explicit or omitted.
The Julia oracle runs the same profile with saved and explicit data.
The independent calculation profiles nuisance terms at each boundary and
compares the likelihood-ratio cutoff on 240- and 320-node integrations.

## 7a. Issue Ledger

The fixed-effect confidence-interval row now includes complete and
masked loadings-only Poisson quadrature. The nested variance-profile
draft remains with its existing owner.

## 8. Consistency Audit

The test distinguishes the fitted marginal objective, the reported
interval algorithm, and the independently solved endpoints. The
interval call leaves the fitted coordinates and likelihood unchanged.

## 9. What Did Not Go Smoothly

The initial 80-node reference was too coarse for the fitted-point
comparison. The 160-node calculation still moved one tail deviance
by 1.12e-7 when compared with 240 nodes. The retained check uses two
higher orders and keeps the 1e-7 cutoff criterion.

## 10. Known Residuals

The final package and site checks await the nine assigned API keys.

## 11. Team Learning

Verify integration precision at the actual profile endpoint as well
as at the fitted point. The profiled nuisance coordinates can make
the endpoint need more nodes.

## 12. Cross-Product Coverage

This covers the checked fixed intercept on complete and masked
rank-one Poisson quadrature fits. It does NOT cover nested quadrature
or calibration of profile coverage.
