# Julia cross-lineage convergence repair

## 1. Goal

Recover convergence in the existing Gaussian cross-lineage regression on Totoro.

## 2. Implemented

A complete Gaussian fit with a phylogenetic loading block now requests the existing optimizer continuation when the fit-coordinate gradient exceeds its limit, even if the estimated likelihood gain already passes the stopping check.

## 3a. Decisions and Rejected Alternatives

Keep the gradient limit and the final phylogenetic convergence checks. Reuse the existing gradient and scaled optimizer retries.

## 4. Files Touched

The complete Gaussian fitter in `src/fit.jl` and the check log.

## 5. Checks Run

On Totoro, Linux Julia 1.13.5, the existing cross-lineage fixture passed all eight checks. The neighboring batch passed 195 checks, including that fixture. The two focused calibrated confidence-set files passed 406 checks.

## 6. Tests of the Tests

The same cross-lineage fixture failed before the continuation change. The maximum fit-coordinate gradient fell from 1.78e-6 to 8.59e-7 against the existing 1e-6 limit. The cross fit passed its Hessian check. The null fit still reports nonconvergence.

## 7a. Issue Ledger

The targeted convergence failure is resolved. Full-package verification remains a separate gate.

## 8. Consistency Audit

The existing likelihood objective, gradient tolerance and final convergence verdict are retained. The additional check is scoped to the complete Gaussian path with phylogenetic loadings.

## 9. What Did Not Go Smoothly

The original optimizer stopped on an objective with almost no resolvable further gain. The early return skipped its continuation even though the phylogenetic verdict still required a smaller gradient.

## 10. Known Residuals

The package-wide run uses an exact Git checkout for the tests that record repository provenance. Release approval requires the complete results.

## 11. Team Learning

When a fit has two stopping checks, the continuation should consider both before returning.

## 12. Cross-Product Coverage

Validation scope field, “does NOT cover” | R changes, interval coverage, post-rank-selection inference, or validation of other packages.

## Landing State

CARRIED-OVER to exact-candidate package verification and GitHub approval.

Golden Set: outside the scope of this numerical repair.
