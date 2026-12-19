# After task | Mixed Poisson and NB2 rank selection

## 1. Goal

Fit and compare two named covariance-source ranks for response panels
containing both Poisson and NB2 counts.

## 2. Implemented

The structured selector accepts a trait vector containing Poisson and
NB2 count markers. Both families use log means. A Poisson cell adds
its conditional score and observed curvature. An NB2 cell with size
`r`, mean `μ` and count `y` contributes score `r(y−μ)/(r+μ)`
and observed negative curvature `μr(r+y)/(r+μ)²`. The joint
Laplace objective uses the normalized conditional masses. Its
gradient uses the existing homogeneous NB2 derivatives for the
size coordinates and how they affect the mode and determinant.

Each NB2 trait estimates a separate size and the fit stores those
values in trait order. Poisson has no dispersion coordinate and the
mixture has no Gaussian residual SD. Both terms of each held score
use the corresponding training estimates. The measured mask keeps
observed zeros and omits unmeasured cells.

## 3a. Decisions and Rejected Alternatives

Use the established NB2 log mass and stable observed curvature.
Use the same admissible size interval, `1e-6 < r < 10000`, for
this mixture's IC and CV paths. Keep the existing distinctions
between homogeneous NB2 IC and CV diagnostics. Evaluate held counts
as probabilities and reject positive joint-minus-training log
scores. Preserve the earlier Poisson–Gamma mixture and the other
previously admitted trait panels.

The shared measured fixture uses trait intercepts, 40 replicated
groups, a fixed phylogenetic group kernel with ridge `1e-8`, and a
named independent group kernel.

## 4. Files Touched

- `src/structured_mixed_rank.jl`
- `src/poisson_rank_sources.jl`
- `src/structured_rank_selection.jl`
- `test/auto/test_structured_rank_mixed_poisson_nb2.jl`
- `README.md` and `docs/src/rank-selection.md`
- `docs/dev-log/check-log.md` and this report

## 5. Checks Run

The parent source is `4e9482b5d84be9a29520a84628c68bc584842e0f).
Julia 1.10.12 ran with one Julia thread and one BLAS thread. Twelve
focused files passed 860 assertions in 56.556 seconds, including 83
specific to the new mixture.

The shared pilot at `(phy=0, tip=1)` used 392 measured counts and
22 free parameters. The log likelihood was `−918.1954181650754`.
The two NB2 size estimates were `0.33214302869102846` and
`0.46823093490619594`. The fresh gradient infinity norm was
`8.23e-7`. The pilot took 12.761 seconds, including compilation.
The coordinating lane's independent objective replay differed by
`3.41e-13` log units at that fitted point.

The corrected shared measured grid qualified all four IC candidates,
with 392 cells and parameter counts 22, 26, 27 and 31. Cell BIC
and group BIC both selected `(0,1)`; their shortcuts returned the
explicit refits exactly. All 16 blocked folds qualified, each with
294 training cells and 98 held cells. The blocked loss selected
`(1,1)` with 927.8612604622 and a successful refit. The CV shortcut
matched the explicit refit exactly. Exporting all 16 training points
took 40.268 seconds and reproduced their public scores exactly.

The coordinating lane independently evaluated the normalized
likelihood at all four full-data endpoints and all 16 training
endpoints. The largest absolute differences were `6.82e-13`
log units for training and `1.02e-12` for held scores. Separately
optimized R and Julia IC fits differed by at most `1.27e-7`
log units. Of the default measured CV folds, 15 supplied scores in
both engines. Their largest absolute score difference was
`2.09e-5` log units. R's default training fit failed at `(1,2)`,
fold 2. Julia's same fold qualified with log score `−236.0277588111`.

Runner, grid, endpoint, and comparison files are under
`~/local-scratch/lanes/g37-mixed-poisson-nb2-julia/`. The reader-source
check passed on 24 source files.

## 6. Tests of the Tests

The source baseline failed at admission of the new response vector. The
regression compares the fixed training and joint likelihoods to
an independent one-dimensional calculation, checks derivatives by
centered differences, and confirms that a masked sentinel contributes
nothing. The tests exercise both size limits on an interleaved trait
order. A blocked-CV control sets the second NB2 trait to zero in one
training split, retains all requested fold records and withholds the
winner. Changing a held NB2 count leaves the fitted training parameters
and training likelihood exactly equal and changes the held score.

## 7a. Issue Ledger

This package report is the Julia record for G37. The R implementation
and paired comparison have their own record in the coevolution rank
ledger.

## 8. Consistency Audit

Inspected complete and masked dispatch, both BIC penalties, and
training-only fitting. The family vector, source covariances and
size coordinates are present in the receipts.

## 9. What Did Not Go Smoothly

The first mixed implementation qualified 14 of 16 measured folds.
The two fold-one starts at ranks `(1,1)` and `(1,2)` hit roundoff in
the latent mode line search. The default automatic selector withheld
a winner on that grid. At each start, the rejected full Newton step
had a fresh score residual of `4.54e-14` and positive observed
conditional precision. The computed objective decreases were
`6.32e-13` and `2.84e-13`, inside bounds of `1.42e-11` and
`1.43e-11` derived from the magnitudes of the Poisson, NB2 and prior
terms. The NB2-only fallback requires this bound, finite objective
and curvature, positive precision, and the unchanged `1e-10`
conditional score threshold. The original incomplete grid, independently incomplete automatic
attempt and SHA256-verified source snapshot remain in the receipt
directory.

## 10. Known Residuals

The reader guide documents API usage with existing data and sources.
A complete matched tutorial, the full package suite and release
qualification are outside this slice's evidence. The report structure
check passed. The repository-wide closeout stopped at a missing gate
ID in the existing `.unlazy/totoro-t4-p6-grid/GATES.md` ledger.

## 11. Team Learning

Memory receipt: the Julia routing manifest, shared symbolic alignment,
fixed-cell receipt and existing homogeneous NB2 derivatives guided
the model implementation and verification.

Golden Set: the archived mixed count and replicated NB2 columns
provide the shared fixture. The same eight omissions and four
whole-group folds are used at every candidate rank.

## 12. Cross-Product Coverage

Covers structured IC and whole-group CV for measured Poisson–NB2
responses with two named grouped covariance sources. This slice
does NOT cover mixtures of NB2 with other families, alternative links,
uncertainty after selection or predictive calibration.
