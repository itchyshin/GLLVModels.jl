# Simulated latent-score extraction and fitted diagnostic checks

## 1. Goal

Read each simulator's generating scores through the ordinary public
extractor and verify the existing Gaussian numerical sanity and
cross-lineage covariance reports against pinned R.

## 2. Implemented

Julia accepts a result from `simulate_site_trait` in
`extract_latent_scores`. The unit tier returns site scores, and the
observation tier returns site-by-species scores. A missing score tier
returns `nothing`. Both levels accept the existing R spellings.

## 3a. Decisions and Rejected Alternatives

The simulator still returns its existing named tuple. The native
extractor copies the score matrix in simulation order. The explicit
named format sorts observation keys as their two text components,
matching the pinned R locale on the checked designs.

## 4. Files Touched

The ordinary extractor is in `src/r_api_extractors.jl`. The paired
simulator and fitted sanity checks are under `tools/r_oracle`, and
the new extractor has a native test under `test/auto`. The public
reference, README, paired tutorial and parity ledger describe the
verified scope.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The 28 paired site-trait, 18 native extractor, and 51 existing
simulator assertions passed. The paired guide ran and rendered in
fresh R and Julia processes. The underlying outputs matched all 36
score keys and axis counts.
The separate fitted Gaussian comparison passed 14 assertions
on the complete and masked cases. All 88 fitted-score regressions
passed. The current-pin cross-lineage test passed 60 assertions.

## 6. Tests of the Tests

The observation-key fixture includes two-digit site and species
labels. For each named Julia row, the tests retrieve the generating
score by key and compare it with the stored value. Independent
random draws require a comparison of row names, shape, and each
engine's own stored scores.

## 7a. Issue Ledger

The ledger has 275 scoped cases across 64 of 284 pinned keys. The
simulated-class dispatch, default scalar refusal, native numerical
sanity summary and the numerical part of the larger diagnostic
report have new paired evidence. The current R fit also verifies the
kernel, shape matrix, module summaries and 16 cross-covariance entries.

## 8. Consistency Audit

The checked R collation was C.UTF-8. All 144 observation keys in the
two-digit fixture agree in order. Both fitted Gaussian engines
reported positive-definite curvature and maximum gradients below
0.01. Their maximum fixed-effect standard errors differed by at most
8.73e-8. The cross-lineage maximum shape covariance difference was
2.51e-7 on the rank-three Gaussian fit. Its covariance rows were joined
by both level labels and both response labels.

## 9. What Did Not Go Smoothly

Sorting the concatenated keys directly put `10_1` ahead of `1_1`.
The paired fixture caught this. Sorting the two components separately
reproduced the observed R order.

## 10. Known Residuals

The R variational score route, other locale orderings and the
rotation and covariance portions of R's full diagnostic summary
remain open. Julia uses its established simulation order for its
default score matrix. The paired kernel covariance check uses explicit
level selectors. R's component and rho metadata remain open.

## 11. Team Learning

Test labels with two-digit IDs before treating row order as portable.
Check named lookups against the generating values so a matching
sequence of row names cannot hide displaced scores.

Memory receipt: D-392. Golden Set: rank-one unit and rank-two
observation simulation, absent score tiers, two-digit keys, and the
complete and masked Gaussian fits.

## 12. Cross-Product Coverage

The matched simulator comparison covers the named score layout for
the checked simulated class. The fitted numerical summary covers
only the ordinary Gaussian routes stated above.

`does NOT cover`

Variational fitting, additional diagnostic fields, release gates,
or the held closing-run PRs.
