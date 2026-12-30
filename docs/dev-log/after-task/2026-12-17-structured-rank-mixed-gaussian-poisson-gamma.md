# Structured ranks for Gaussian, Poisson, and Gamma traits

## 1. Goal

Verify the public named rank workflow and fitting shortcut for the three
response families, and give readers a runnable tutorial.

## 2. Implemented

The named-source `select_lv()` and `fit_gllvm()` accept a family vector
containing Gaussian, Poisson, and Gamma traits. The joint scorer already
handled these components. The selector's family check now admits the
combination. The Gaussian traits share a residual SD, each Gamma trait
has its own shape, and Poisson traits use log means. The existing Gamma
restrictions with other families and the NB2 pairing rule still apply.

## 3a. Decisions and Rejected Alternatives

The selector uses the existing component likelihoods and shared fixture.
The held-score check uses the observed trait rows in each held split.
The example uses the nominal count of free parameters at near-zero variances.

## 4. Files Touched

- `src/structured_mixed_rank.jl` and `src/structured_rank_selection.jl`.
- `test/auto/test_structured_mixed_exponential_rank.jl`,
  `test/auto/test_structured_masked_mixed_rank.jl`,
  `test/auto/test_structured_rank_mixed_gaussian_gamma.jl`,
  `test/auto/test_structured_rank_mixed_poisson_gamma.jl` and
  `test/auto/test_structured_rank_mixed_gaussian_poisson_gamma.jl`.
- `README.md`, `docs/src/rank-selection.md` and its
  `docs/src/assets/structured-rank-mixed-gaussian-poisson-gamma.csv` and
  `docs/src/assets/structured-rank-mixed-gaussian-poisson-gamma-cv.png`.
- `docs/dev-log/check-log.md` and this report.

## 5. Checks Run

The public test uses five interleaved traits and two measurements in
each of 40 groups. It compares the same 392 measured cells at four rank
pairs. Cell BIC uses 392 and group BIC uses 40. Each of the 16 held
comparisons trains on 294 measured cells and scores 98 held cells.
Cell BIC, group BIC and blocked CV choose `(phy=1, tip=1)`. The Julia
blocked loss is approximately 537.23. The shortcut logs the same
candidate and fold results and returns the same full-data fit as the
explicit selector, for both cell BIC and blocked CV. Removing one
Gamma trait from the first training split withholds the CV winner and
reports the missing trait.

Julia 1.13.4 with one Julia and one BLAS thread passed all 77 assertions
in the new public test and 366 checks in six neighboring files. The
run used `--startup-file=no --compiled-modules=existing --pkgimages=existing`
on base `bf56c814`. The independent reader ran the literal example against
the final source. The changed tutorial section rendered locally with its
figure and linked data files.

## 6. Tests of the Tests

The score check uses the measured held trait rows. A continuous
measurement allows a positive finite log density. A held set made
entirely of discrete measurements requires a finite, nonpositive log
probability. The tests include a Gaussian-only held fold with a positive
score and a Poisson-only held fold checked against a standalone Poisson
calculation. They also check rejection of a positive count-only score.

## 7a. Issue Ledger

This slice closes the local three-family admission gap and the
discrete-only held-score check for mixed responses.

## 8. Consistency Audit

The test checks the observation mask cell by cell and recomputes the two
BIC formulas. Rose checked the fitted parameter mapping and that the
admission edit preserves the other family restrictions. The reader
verified that the tutorial's shortcut matches its explicit CV refit.

## 9. What Did Not Go Smoothly

Limited disk space called for the existing compiled depot and a focused
chapter render.

## 10. Known Residuals

Full package CI, a full site build and publication are release steps.
Rank recovery and calibration of predictive scores need separate evidence.

## 11. Team Learning

Memory receipt: the file-level lane check and path lease kept this change
separate from the ordinary-selector weights work.

Golden Set: the completion-overclaim and worktree detectors were checked
with the local regression self-test.

## 12. Cross-Product Coverage

The checks cover the versioned two-source fixture, nominal information
criteria, blocked CV, and both explicit and automatic fitting routes.
The wider family, structure and release gates remain in the coverage plan.
<!-- does NOT cover: wider family and structure coverage or release qualification -->
