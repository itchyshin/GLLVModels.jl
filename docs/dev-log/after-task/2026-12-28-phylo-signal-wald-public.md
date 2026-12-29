# Gaussian phylogenetic signal intervals

## 1. Goal

Fit the Gaussian phylogenetic and ordinary cluster diagonals through
the same wide and long formula workflow, then match pinned R's fitted
signal interval on that model.

## 2. Implemented

Ordinary Julia `gllvm` fits the paired `phylo_indep` and `indep` terms
using the existing Gaussian source likelihood. Ordinary
`profile_ci_phylo_signal` reports the fitted signal and its numeric
Wald interval. The same endpoints are available in
`extract_phylo_signal(...; ci=true)` through either checked method,
with explicit fitted source selectors.

## 3a. Decisions and Rejected Alternatives

The signal is the phylogenetic share of the two cluster variances.
The observation residual stays in the marginal likelihood. The Wald
calculation propagates the full fitted covariance to the logit variance
ratio and transforms its endpoints. The report keeps the pinned
`wald(numeric)` label, including when the request uses the profile name.

## 4. Files Touched

The paired formula reuses the quoted kernel fitter. Its report adapter
is in `src/r_api_phylo_signal_wald.jl`. The changed extractor method
applies to `GaussianSourcesFit`. Source help and the paired guide show
the two layouts and the interval choices.

## 5. Checks Run

All 79 focused and 132 neighboring assertions passed. The pinned R
and response-naming candidate fixtures matched byte for byte.
The two exact tutorials ran in fresh R and Julia processes. In those
examples the largest signal estimate gap was 1.37e-6 and the largest
endpoint gap was 1.29e-6. The existing local R reference pages were
available. The local Julia site passed 39 rendered pages and 25 navigation
targets. The paired calls and Wald help appear in the rendered site.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96. Julia branch
codex/api-ledger-1226 at f2655ddc089f1619e3d5a03acbbef1c1f2571f16
plus local changes.

## 6. Tests of the Tests

Reverse the covariance term order and request responses in different
orders in the two layouts. Repeat an index and check invalid indices
and the explicit empty selection. Match signal estimates and intervals
by fitted response name. Give the ordinary term a different grouping
column to check its refusal.

## 7a. Issue Ledger

Four scoped cases bring the inventory to 1,153 cases on 227 of 284
keys. The pinned name checker and both deletion controls passed.
PR #2277 remains open on its original head. Its draft methods apply to
other fit types. The pre-existing file-append merge collision remains.

## 8. Consistency Audit

The fitted likelihood, cell count, two source names, point estimator
and endpoints agree on the tested layouts. The existing single-kernel
and crossed point routes passed their regressions. The broader package
suite stays on the acceptance ledger.

## 9. What Did Not Go Smoothly

The paired formula previously reached the single-indep dispatcher,
which refused the call. A fit built with explicitly supplied sources
first established the likelihood match. The crossed regression also
needed its complete pinned fixture directory for the two link reports.
The reference build restarted after correcting the point-only help.

## 10. Known Residuals

The checked case has complete Gaussian responses, replicated units,
a unit-diagonal phylogenetic kernel and estimable interior variances.
Pinned R refuses the separate curve call on this fit. Its folded
loading-plus-diagonal profile can target the diagonal-only share.
Both routes remain visible in the acceptance ledger.

## 11. Team Learning

Test the variance components that enter the point report separately
from those held fixed in a profile. For a folded fit, pinned R
reported a diagonal-only profile point of 2.69e-7 where the full
signal estimate was 0.8904.

Memory receipt: D-392 and the local 2026-12-28 AGENT_LOG entry.
Golden Set: two diagonal components, reversed terms and response
order, repeated selectors, distinct grouping refusal and matched
Gaussian wide and long intervals.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to the folded profile,
profile curves, bootstrap, liability-scale intervals, singular
information and non-Gaussian or incomplete-grid fits.
