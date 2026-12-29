# AGHQ variance profile audit

## 1. Goal

Check whether the separate Julia AGHQ profile draft supplies the pinned
R contract on the same complete rank-one Poisson data.

## 2. Implemented

Archived the draft source and ran the same-count fit, variance profile
and admission probes. Recorded likelihood and profile status separately.
The parity candidate and the draft worktree retain their source.

## 3a. Decisions and Rejected Alternatives

The audit uses the R package's existing 55-unit fixture and 15 nodes.
The two profile points shared by both engines and the additional Julia
grid point are checked separately. Leave the interface row open while
the admission and boundary differences remain.

## 4. Files Touched

Audit scripts, counts, fixed coordinates and logs are in
`../gllvm-runtime/aghq-profile-paired-1229/`. The acceptance ledger
records the outstanding condition.

## 5. Checks Run

The pinned R runtime used `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia ran archived draft `2ebd3eacd` in a separate environment.
Both R runs regenerated identical counts and profile tables. At the
same fixed parameters, the negative log likelihood differed by
4.55e-13. The separately profiled likelihoods differed by 1.10e-11
at zero variance and 2.67e-10 at variance 0.02.

R normalizes the fitted second variance to zero. The draft retains
6.62e-7 and includes it as an extra point. Its zero-variance row is
`better_than_fit`. R marks that row `ok`. The Julia likelihood at its
unrestricted estimate is lower by 1.50e-6. A separate loadings-only
fit converged in both engines. Pinned R refuses its profile and the
draft returns one. Both profile calls leave the fitted state unchanged
on the nested fixture.

## 6. Tests of the Tests

The verifier checks the result keys before the numerical values. The
loadings-only control separates model admission from the nested
solver's convergence. Evaluating the draft objective at R's exact
parameters separates the likelihood from the fitting result.

## 7a. Issue Ledger

The `aghq_psi_profile` export row remains open. The existing Julia
implementation is in `antigravity/g5-aghq-psi-profile-1226`. The ordinary
Julia formula path is a separate outstanding check.

## 8. Consistency Audit

The R profiler checks the retained nested optimizer flag. Its public
fit-health verdict on this fixture is `not_converged`. Retain that
distinction in descriptions of the result.

## 9. What Did Not Go Smoothly

The first scratch driver referred to an obsolete fitted-parameter
field. The corrected driver completed and verified that profiling
preserves the saved coordinates.

## 10. Known Residuals

The draft needs an explicit treatment of the zero-variance boundary
and agreement on admission for loadings-only fits. The audit covers
one complete rank-one fixture.

## 11. Team Learning

A better profile at the variance boundary can be real even when the
two engines evaluate the same likelihood. Compare fitted-coordinate
and profile evidence before adjusting numerical tolerances.

## 12. Cross-Product Coverage

The label `does NOT cover` applies to interval calibration, additional
families and DRM models.
