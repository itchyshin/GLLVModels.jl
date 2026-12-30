# After Task | Measured zero-inflated NB2 ranks

## 1. Goal

Fit structured zero-inflated NB2 (ZINB2) rank candidates on measured counts and
score whole held groups at the parameters estimated on the training counts.

## 2. Implemented

The Julia rank selector and fitting shortcut accept a Boolean mask or derive
one from missing counts. The likelihood gathers each measured count's
response-specific NB2 size. The gradient sums the measured size contributions
back to the corresponding response. Initialization estimates a separate
starting log size from each response's measured counts.

Information criteria use measured cell or group totals. Fold rows report those
totals for training and held data. The joint and training likelihoods use the
same parameters estimated from the training data.

## 3a. Decisions and Rejected Alternatives

The measured path uses the existing zero-inflated count selector. Its size,
signed-precision and optimization criteria apply to the measured likelihood.
The measured covariance-source diagonal check applies before optimization.
The regression fixture uses two responses with deliberately different sizes
and unequal measurement counts. No statistical assumptions beyond the existing
structured ZINB2 model were introduced.

## 4. Files Touched

- `src/structured_rank_selection.jl`
- `src/structured_zip_rank.jl`
- `test/auto/test_structured_zinb2_rank.jl`
- `test/auto/test_structured_zip_rank.jl`
- `docs/src/rank-selection.md`
- `docs/dev-log/check-log.md`
- `docs/dev-log/after-task/2026-12-15-masked-zinb2-rank.md`

## 5. Checks Run

Julia 1.13.4, one Julia thread and one BLAS thread. The focused process
included `test/auto/test_structured_zinb2_rank.jl`,
`test/auto/test_structured_zip_rank.jl`, and
`test/auto/test_structured_zib_rank.jl` with `--project=. --startup-file=no`.
The main run passed 479 ZINB2 assertions (124.13 s), 387 ZIP
assertions (11.13 s), and 383 zero-inflated binomial assertions
(10.05 s). These are Julia elapsed times by test file within one
process, including compilation for the first use of each path.
The separate measured-source confounding control passed two assertions
(9.85 s elapsed). The extracted tutorial's masked site-BIC example ran
in 18.49 s. All four attempts succeeded with 428 measured counts each.
Site BIC selected `(phy = 0, tip = 1)` on this example.

`python3 tools/check_reader_surface.py --landing-contract` passed the
landing contract and scanned 24 reader-facing sources. `git diff --check`
passed. The after-task report passed the structure check. The combined
ledger check stopped at the pre-existing
`.unlazy/totoro-t4-p6-grid/GATES.md`, where a gate lacks an explicit ID.

## 6. Tests of the Tests

The frozen-point checks reconstruct the measured covariance separately,
swap the two sizes to confirm the value changes, and compare every outer
gradient coordinate with a central difference in both covariance factor
layouts. The fitted check measures 551 cells and estimates sizes of 1.6665
and 4.9974. A change to one measured held count changes the held score with
the same training parameters and likelihood. Removing every measured training
zero for one response produces a failed fold without a selected rank.
A separate control makes two distinct full-data covariance sources identical
on the measured columns of one response and checks the refusal.

## 7a. Issue Ledger

The Julia implementation is part of G17b. The coordinator owns the paired
production fits and saved-point replay on the archived fixture. Local branch
only.

## 8. Consistency Audit

The focused process exercises complete ZIP, complete ZINB2, complete
zero-inflated binomial and the existing masked ZIP path. The zero-inflated
binomial refusal for incomplete responses remains covered. In the tutorial,
the mask has the response shape and the blocked score description specifies
measured training counts for size estimation. Independent audit of the
paired runs remains with the coordinating lane.

## 9. What Did Not Go Smoothly

The repo-wide preflight reported an active masked Beta branch that also
touches the selector. The work stayed in the assigned isolated branch.
The first run of the confounding control stopped in fixture construction.
Adding the required group labels let it reach the intended admission check.
The synthetic workflow's line search encountered an out-of-range size,
recorded it in diagnostics, and converged at interior sizes.

## 10. Known Residuals

The full package suite and rendered Documenter build are pending. The
fitted R and Julia comparison and independent public-claim review remain
open. The local checks use deterministic small fixtures and do not establish
selection calibration.

## 11. Team Learning

When measured cell counts vary by response, gather per-response parameters
with the measured response indices and return their derivatives through the
transpose of the measured intercept design. Complete column-major repeats
and reshapes assume equal counts per response.

Memory receipt: the Julia route and validation harness informed the focused
test ladder. Golden Set: the existing signed-curvature, positive-mass and
interior-size controls ran with the adjacent-family tests.

## 12. Cross-Product Coverage

The Julia checkpoint covers information criteria, measured held-group
prediction and the fitting shortcut for intercept-only ZINB2 with named
covariance sources. It does NOT cover masked zero-inflated binomial,
covariate models, rank-selection calibration or public-release validation.
