# Paired Gaussian phylogenetic covariance refits

## 1. Goal

Expose the two single-fit covariance comparisons on the ordinary Julia
API. Check both against pinned gllvmTMB.

## 2. Implemented

The Julia diagnostics replay the retained Gaussian measurements, mean
design, source grouping and any fixed observation standard deviation.
The diagonal refit supports two visits per cluster. The unstructured
refit uses the same unit and cluster column. Both return the alternative
fit, named covariance components, relative disagreement, likelihood-ratio
statistics and fitted boundary flags.

## 3a. Decisions and Rejected Alternatives

The diagonal comparison treats the latent model as the larger model.
The unstructured comparison treats the refit as the larger model.
The nested-model interpretation requires matching phylogenetic covariance.
A different covariance can be supplied explicitly for a descriptive
comparison. The legacy two-fit signature still forwards with a warning.

## 4. Files Touched

The ordinary methods live in `src/r_api_two_psi_comparisons.jl`.
The formula fit records the source kind and attenuation. The paired oracle
checks both reports against pinned R. The guide uses wide and long input
and the reference documents both signatures.

## 5. Checks Run

All 92 paired checks and 127 existing diagnostics checks passed. Both guide examples ran. The local Julia site passed 39 pages and 25 navigation targets, including both help entries and the data download.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local edits.
The pinned and response-naming R fixtures are byte-identical.

## 6. Tests of the Tests

Match covariance entries by both response labels before comparing values.
R stores the first two response labels in the opposite order to
Julia. The tests also check the refit likelihood and fixed observation
scale separately from the original fit. The baseline calls use an
ordinary matrix fit to exercise the existing forwarding contract.

## 7a. Issue Ledger

The inventory has 1,178 scoped cases on 252 of 284 pinned entries.
The name inventory deletion controls passed.

## 8. Consistency Audit

The diagonal and full likelihood-ratio statistics differ by 4.49e-6
and 3.26e-6 across the paired guides. Both engines return three
degrees of freedom on both fixtures. The relative RMSE uses the
magnitude of the alternative fit as its denominator.

## 9. What Did Not Go Smoothly

The earlier response-naming R library refused to rebuild the alternative
from a long `response` formula. The newer candidate already carries the
parser fix and passed the clean example without R source edits this turn.

R estimates the smallest phylogenetic unique SD near its reporting
cutoff. Julia estimates it below the cutoff and reports a boundary on
both fits. The reported p-values are approximate and the warning is
part of the Julia result.

## 10. Known Residuals

The paired oracle covers two complete Gaussian formula layouts. Tree and
matrix overrides, a phylogenetic-only fitted model, other response
families, and the full package suite remain open.

## 11. Team Learning

A close match in implied covariance can coexist with different boundary
verdicts on a weakly identified variance. Check the fitted SD and each
boundary rule independently of the likelihood and covariance report.

Memory receipt: D-392 and the local GLLVM two-Psi AGENT_LOG entry.
Golden Set: replicated diagonal refit, fixed-scale full refit, labeled
covariances, boundary threshold and old two-fit calls.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to other fit classes and to the
DRM covariance workflows.
