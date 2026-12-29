# Ordinary independent Gaussian unit formulas

## 1. Goal

Fit the same independent Gaussian unit diagonal in wide and long data,
with either separate response variances or one shared variance.

## 2. Implemented

Use `gllvm` with `indep(1 | unit)` in a wide formula or
`indep(0 + response | unit)` in a long formula. The observation SD is
the same small fixed value as in the corresponding R model. The
default independent fit estimates one unit variance per response.
Use `common = true` to estimate one shared variance. Both models
contain zero latent axes and report two variance-share columns.

## 3a. Decisions and Rejected Alternatives

The mean and variance estimates follow the constrained Gaussian
likelihood directly. The shared fit uses one variance coordinate in
the parameter count and the unit-effect SD calculation. The fit
evaluates the diagonal likelihood without building a dense covariance. The low-level
per-variance fitter still requires a positive latent rank.

## 4. Files Touched

`src/r_api_independent_gaussian.jl` implements formula admission and
fitting. `src/r_api.jl` wires dispatch and the post-fit counts and
shares. `src/r_api_re_sd.jl` uses the fitted variance coordinates.
`src/r_api_extractors.jl` constructs the independent correlation
report directly from the positive covariance diagonal.
The paired runners are in `tools/r_oracle/independent_gaussian.R`
and its Julia companion. The README, parity and extractor guides,
inference help and design note record the workflow.

## 5. Checks Run

All 1,241 formula and covariance checks passed. The largest likelihood
difference was 8.0e-13 and the largest unit-effect SD difference
was 8.6e-10. All 99 native Gaussian and API checks and 4,163
existing unit-SD checks passed. The two R fixture trees matched
byte for byte.

The exact paired guide ran in clean Julia and R sessions. Julia's
PATH contained neither R nor Rscript. The numerical check matched
the likelihoods and the measured and fitted parameter counts.

All 39 Julia pages rendered locally. The audit verified both
layouts, the example data and 25 checked navigation targets.
The existing 369-page R naming candidate passed its audit.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The common and separate fits count five and eight parameters on
the same 256 measurements. The checks compare the estimated unit
covariance and all cell-level SDs separately. The long rows are
reversed before fitting. The tests also check both response
spellings, implicit wide intercepts, duplicate cells and absent
measurements. A reordered wide fixture checks label and coefficient
order. Rescaling two responses by 1e80 checks that the reported
correlation diagonal remains one.

## 7a. Issue Ledger

The two new scoped cases cover `indep` and `getREsd`. Both inventory
deletion controls passed. The ledger has 961 cases over 184 of 284
pinned keys.

## 8. Consistency Audit

An independent numeric review checked the likelihood,
parameter counts and reports, then reviewed the fixes. A separate design review checked
admission and identifiability for the adjacent dependent formula.

The shared and separate Gaussian cases retain their fitted unit
levels and report zero off-diagonal unit correlations on the tested
interior grid. Existing positive-rank variance-share and unit-SD
checks ran on the same source. Replicated unit-tier and structured
kernel work were kept outside this patch.

## 9. What Did Not Go Smoothly

For a constant response, the pinned R solver leaves a tiny positive
unit variance and reports boundary health. Julia's closed-form fit
lands exactly at zero and returns unavailable unit-effect SDs with a
warning. The likelihoods still agree within the boundary tolerance.
Pinned R reports zero correlations. Julia reports undefined entries
for pairs involving the constant response.

## 10. Known Residuals

Boundary uncertainty and correlation remain open. The formula
coverage is for complete unweighted intercept models with one
measurement per response and unit. The long fixture uses observed
strings. A separate R probe confirmed nonalphabetical declared
factor order and refusal of an unused level. Julia currently sorts
observed long labels. The adjacent full dependent
model leaves the residual and full unit covariance confounded in
this layout. Its pinned fitted observation SD changes across
optimizer settings while the likelihood stays the same. The
replicated routes and the full Julia suites remain open. The shared
AGENTS.md phase snapshot has overlapping foreign revisions. This
report and the handoff carry the local milestone pending reconciliation.

## 11. Team Learning

Check the number of fitted variance coordinates directly. Four
equal reported variances can come from a single fitted coordinate.
An unchanged likelihood also cannot establish an identified split.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: both layouts, common and separate unique variances,
two variance-share columns, positive-rank regressions and a
constant-response boundary.

## 12. Cross-Product Coverage

The checked fits have Gaussian responses, response intercepts and
one independent unit diagonal, with four complete responses on 64 units.

`does NOT cover`

Repeated within-unit observations, other grouping structures,
general mean covariates, missing cells, declared categorical response
levels or boundary Wald and correlation equivalence.
