# Julia formula routes for phylogenetic and fixed-matrix animal ranks

## 1. Goal

Connect quoted Julia formulas to the existing covariance-source fitters for numeric and automatic phylogenetic ranks and for automatic Gaussian animal ranks. Keep the paired examples runnable with matching R and Julia fixture files.

## 2. Implemented

The quoted formula fixes or searches each source rank independently. A numeric rank of zero with trait-specific variances keeps the source's diagonal in every candidate. The automatic animal formula requires a supplied relationship matrix at scale one, complete Gaussian identity-link data, one observation per group, a known positive observation SD, and cell-based BIC.

The animal covariance guard aligns the kernel to the fitted groups and compares its Frobenius-normalized matrix with normalized identity. The cutoff is `1e-10`. Both engines rescale by the largest absolute matrix entry before computing the norm.

The implementation reuses Julia commits `eb9f0f2ac` and `ddb2ebfa0`, plus the local `model_terms` binding from `768954d0f`. Base `c685fef5023efa353ee673b7586e8284afbd1498`. Implementation and regression tests `96a5a7fbc37067e84294f0a03ecf081353481de9`. The follow-up commit changes reader prose and a heading link.

## 3a. Decisions and Rejected Alternatives

Use the existing structured source selector for candidate likelihoods, parameter counts and BIC. Separate a covariance guard pass from successful optimization on a weakly distinguished kernel. Use the documented standalone mesh and fixed-kernel interfaces for spatial covariance.

Assumption made during implementation: run the focused checks with one BLAS and Julia thread per process on the local Mac. Published and hosted checks follow their existing workflows.

## 4. Files Touched

- `src/formula.jl`
- `src/structured_rank_selection.jl`
- `test/auto/test_animal_auto_formula.jl`
- `test/auto/test_phylo_latent_formula_parity.jl`
- `README.md`
- `docs/make.jl`
- `docs/src/api-keyword-grid.md`
- `docs/src/api.md`
- `docs/src/rank-selection.md`
- `docs/src/assets/animal-fixed-a-A-ordered.csv`
- `docs/src/assets/animal-fixed-a-Y-sites.csv`
- `docs/src/assets/animal-fixed-a-labels.txt`
- This receipt

## 5. Checks Run

The two worktrees' three animal fixture files matched byte for byte. The source documentation check reported `LANDING_CONTRACT_PASS` and `READER_SURFACE_PASS source_files=25`. The staged diff passed `git diff --cached --check`. The after-task
structure check passed. The combined closeout check reported an unreadable
older ledger at `.unlazy/totoro-t4-p6-grid/GATES.md`, where a gate lacks
an explicit ID followed by a colon.

The exact-source Julia 1.10.14 focused run passed 192 assertions. The counts
were 60 for the animal formula, 44 for the phylogenetic formula, and 88
for adjacent Lognormal source selection. Julia 1.13.4 passed the two
formula regression files with 104 assertions in a process started before
the final numerical prescaling edit. A fresh Julia 1.13.4 process passed
all six checks of the final guard, including identity multipliers
`1e-300` and `1e308`.

The animal tutorial's Julia code ran verbatim from the fixture directory
on Julia 1.10.14. All four candidates returned `:ok` with 144 measured cells.
The formula and explicit source API chose `(animal=0, tip=0)` with BIC
`469.7994876528712`. Relative to the pinned R rows, the largest absolute
differences were `4.10e-08` in log likelihood and
`8.20e-08` in BIC.

The full local Documenter build exited zero with the same package source.
The rendered reader check passed on all 39 pages. A draft-mode preview
verified the corrected keyword-grid link against its actual heading ID
and compared all three animal downloads byte for byte. The last prose
changes clarify the known observation SD argument and recommend checking
curvature diagnostics before reporting intervals.

At 36 units, the normalized Frobenius distances for diagonal-plus-constant kernels with perturbations `1e-11` and `1e-10` were `5.916079783099616e-11` and `5.916079783099616e-10`, respectively.

## 6. Tests of the Tests

The regression checks require the formula's covariance error for identity, twice identity and the `1e-11` perturbation. The `1e-10` case exercises that same guard directly. The held-zero tests check both directions and require that only the searched source appears in the rank keys. They compare likelihoods against the matching rows in the full grid and check that the held component retains positive diagonal variances.

## 7a. Issue Ledger

This is the local Julia slice of the paired formula and animal-rank integration. The paired coordinator owns the shared check journal and integration decisions.

## 8. Consistency Audit

The README, API reference, formula keyword grid and tutorial use the same formula keywords. The tutorial shows ordinary and phylogenetic ranks with a supplied kernel, Gaussian animal BIC with a fixed observation SD, and the existing routes for spatial covariance. The selected source and fit keys follow the order of the formula's sources.

## 9. What Did Not Go Smoothly

The upstream animal patch included context from the old spatial branch. Applied the in-scope hunks and rebuilt their local context against the pinned base. Juliaup exposes Julia 1.13.4 through its installed `release` channel.
The tutorial evidence showed that the sign of the near-zero Hessian
eigenvalue for `(animal=0, tip=1)` can depend on Julia version. The
wording now recommends checking curvature diagnostics before reporting Hessian-based intervals.
The draft documentation preview needed a canonical macOS temporary path.
Its rendered heading IDs also revealed a case-sensitive fragment, which
was corrected in the keyword grid.

## 10. Known Residuals

Full package suites, hosted CI, independent review and site publication remain integration gates. The fitted cross-language comparison is limited to the shared response and kernel fixtures. Site deployment and the public reference link depend on paired integration.

## 11. Team Learning

Use matrix-scale normalization before comparing an animal covariance to identity. Verify admission thresholds with small matrix-only tests and compare optimizer output on a distinct, fitted fixture.

Memory receipt: checked the coevolution rank-selection gate ledger and the Julia repository's routed verification and ownership instructions. Golden Set: outside this local formula regression slice.

## 12. Cross-Product Coverage

The targeted checks cover Julia fixed and automatic phylogenetic formulas, fixed animal formulas on the measured mixed-family fixture, and automatic animal BIC with a complete Gaussian fixture. The slice does NOT cover automatic animal selection for other responses, masks, likelihood criteria other than BIC, held-group CV, estimated spatial formula kernels, or interval calibration.
