# Gaussian and Gamma fixed-point check

## 1. Goal

Check the G41a likelihood for interleaved Gaussian and Gamma traits at fixed
coordinates, with complete and measured responses.

## 2. Implemented

The optimizer takes one common log residual SD for Gaussian cells followed by
one log shape per Gamma trait in original response order. Both Gaussian rows
use the first coordinate. The Gamma rows in the shared fixture use coordinates
two, three, and four. The same layout is used for the likelihood, outer
derivatives, starts, fit output, and training-to-joint replay.

The Gaussian cells use the normalized identity-mean density. For Gamma
cells with response `y`, log mean `eta`, and shape `alpha`, the
score is `alpha * (y * exp(-eta) - 1)` and observed negative curvature is
`alpha * y * exp(-eta)`. The Gaussian-conditioned latent mode is mapped
back to the joint coordinates for the normalized Laplace calculation.

## 3a. Decisions and Rejected Alternatives

Use the existing Poisson–Gamma shape diagnostics and report the original
Gamma row when a shape crosses a limit. Keep the composition restricted to
Normal and Gamma markers. Poisson–Gamma and Poisson–NB2 retain their existing
dispersion layouts. Any Gamma composition with a third family is refused.

The shared fixture uses the recorded positive-definite kernel as written and
uses the supplied per-trait replacements for the eight missing entries in
the complete version. The measured version excludes those eight entries.

## 4. Files Touched

- `src/structured_mixed_rank.jl`
- `src/poisson_rank_sources.jl`
- `src/structured_rank_selection.jl`
- `test/auto/test_structured_rank_mixed_gaussian_gamma.jl`
- `test/auto/test_structured_mixed_subsets_rank.jl`
- `docs/dev-log/check-log.md`
- `docs/dev-log/after-task/2026-12-15-mixed-gaussian-gamma-fixed-point.md`

The numeric replay script and its CSV are local task artifacts beside the
isolated checkout.

## 5. Checks Run

Base source `d379c3d8fc0405754c9bc8df80c60589d8c22344`. Julia 1.13.4
used one Julia thread and one BLAS thread. Nine structured mixed-family
files passed 702 assertions in 55.70 seconds. The new file checks complete
and masked starts, fit records at zero iterations, coordinate assignment,
finite-difference gradients, and shape diagnostics.

The shared replay checked all four rank pairs for both complete and masked
data, including the direct joint objective and the training and joint
fold-scoring functions. The masked fold used 294 training cells and 98
held cells. The maximum absolute error across the four dispersion-gradient
coordinates was 1.27134570e-8. The replay took 17.02 seconds. The
coordinator's independent calculation agreed within 2.27373675e-13 for
training, 3.41060513e-13 for joint, and 3.97903932e-13 for held log density.
See the coevolution receipt
`.unlazy/rank-selection/mixed-gaussian-gamma/julia-independent-comparison.log`.

Julia 1.12.6 completed the same replay in 32.07 seconds including
precompilation. Its maximum gradient discrepancy was 1.55556279e-8. The
two Julia versions agreed within 2.27373675e-13 log units.

The replay read `responses.csv` and `group-kernel.csv` with respective
SHA-256 digests
`3e19f4531e1c1f8569e060f727c0202a044e9ffc31a57c4aac5ffadd2466a4d2` and
`d9232dd15de29f2e2f8f9a101775626357850d3ddf0174696da1d42bf738eba1`.

## 6. Tests of the Tests

The new test failed at family admission on the base source. The
positive tests inspect the indices and their distinct numerical values
before comparing each analytic log-dispersion gradient with a centered
difference. The negative tests exercise Gaussian–NB2 and three-family
admission, a zero Gaussian variance, and a Gamma shape at its existing
upper diagnostic.

## 7a. Issue Ledger

The local candidate addresses coevolution gate G41a. The fitted selector
grid is a later gate.

## 8. Consistency Audit

The complete and masked score functions both pack the fitted dispersion
coordinates. The fixed-point replay exercises both this packing and the
separate model start path covered by the focused test. The test suite
also exercises the existing combinations across Gaussian and non-Gaussian
subsets, mixed Poisson–Gamma, and mixed Poisson–NB2.

## 9. What Did Not Go Smoothly

The first replay command gave the independent source an explicit rank
argument. The public source constructor rejected it. The runner now
represents rank zero as an independent source and rank one as a latent
source with trait-specific diagonal variances.

## 10. Known Residuals

The report structure passed. The combined closeout validator stopped on
the existing missing gate ID in `.unlazy/totoro-t4-p6-grid/GATES.md`.

The fitted Julia grid, full package suite, and release checks remain
outside this local check. CARRIED-OVER on `codex/rank-gaussian-gamma-julia`
for independent G41a review and the coordinator-owned fitted pilot.

## 11. Team Learning

Memory receipt: the Julia route manifest, lane ownership rules, and the
shared coevolution alignment anchored this slice. A dispersion vector
needs to be checked through start construction, derivative accumulation,
fit extraction, and held-score reassembly.

Golden Set: no known-mistake fixture applied. The focused regression uses
an interleaved measured response fixture and the replay uses the shared
coevolution data and kernel.

## 12. Cross-Product Coverage

Covers the complete and masked Gaussian–Gamma likelihood and dispersion
gradient at fixed coordinates, with source ranks zero and one. This
fixed-point check does NOT cover optimization, fitted rank ranking,
calibration, or public release.
