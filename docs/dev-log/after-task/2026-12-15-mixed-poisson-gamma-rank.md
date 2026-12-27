# After task | Mixed Poisson and Gamma rank selection

## 1. Goal

Compare two-source ranks for a response panel containing Poisson counts
and Gamma amounts. Verify the measured likelihood and the public IC and
whole-group CV paths on the source-pinned Julia candidate.

## 2. Implemented

The structured trait-vector interface accepts one or more Poisson traits
and one or more Gamma traits. Both use log means. In the joint mode, a
Gamma cell with response `y`, mean `μ`, and shape `α` contributes score
`α(y/μ − 1)` and observed negative curvature `αy/μ`. A Poisson cell
contributes score `y − μ` and observed negative curvature `μ`. The
normalized marginal likelihood uses the joint mode and observed
curvature. The analytic gradient includes the effect of each log shape
on the conditional mode and Laplace determinant.

The optimizer has one shape coordinate per Gamma trait in original
trait order. The fit stores those estimates in `shapes`. Poisson adds
zero dispersion parameters and `gaussian_sd` is `nothing`. Both terms of
a joint-minus-training fold score use the training shape estimates.
Existing group and response-mask checks govern admission.

## 3a. Decisions and Rejected Alternatives

Use the existing grouped covariance source span and reuse the normalized
homogeneous Gamma density and its log-shape derivative. Preserve the
previously supported mixed family combinations. Restrict the new Gamma
branch to vectors containing both Poisson and Gamma markers. Use the
existing Gamma shape eligibility threshold and refer back to the
original trait row if that threshold is crossed.

The shared test case uses trait intercepts and two named fixed group
kernels. The Julia grid uses a group-kernel ridge of `1e-8`. The R
coordinate replay uses `9.99999983930522e-09`, reconstructed from
R's native group precision.

## 4. Files Touched

- `src/structured_mixed_rank.jl`
- `src/poisson_rank_sources.jl`
- `src/structured_rank_selection.jl`
- `test/auto/test_structured_rank_mixed_poisson_gamma.jl`
- `README.md` and `docs/src/rank-selection.md`
- `docs/dev-log/check-log.md` and this report

## 5. Checks Run

The parent source is `a0cfc324c0924a357053081462556696b739305b`.
Julia 1.10.12 ran with one Julia thread and one BLAS thread. The nine
focused test files passed 706 assertions in 44.305 seconds, including
75 for Poisson and Gamma. The synthetic regression covers complete and
masked CV. At the cell-BIC fit in the synthetic case, shape estimates
2.7849 and 8.4602 recovered the two generating shapes, 3 and 7, within
the predeclared tolerance for that small sample. The reader-source check
passed on 24 files. The local render log is in the receipt directory.

The shared measured fixture has five traits and 392 observed cells across
40 groups. All four IC candidates qualified. In order
`(phy=0, tip=1)`, `(0,2)`, `(1,1)`, `(1,2)`, their parameter counts
were 22, 26, 27, and 31. AIC, cell BIC and site BIC select `(1,1)`.
All 16 blocked-CV folds qualified with 294 training cells from 30
groups and 98 held cells from 10 groups. Blocked CV selects `(1,1)`
with loss 813.9957295436 and a valid full-data refit. Both public
shortcuts reproduced the explicit refit parameter vectors exactly.
IC, CV and their shortcuts took 40.340, 51.434, 27.342 and 47.858
seconds respectively, including compilation in the explicit calls.

At R's fitted `(0,1)` coordinates, Julia gave
`−821.28093040019553` versus R's `−821.280930400231`. The absolute
difference was `3.55e-11` log units. Independent Julia optimization
at that rank gave `−821.3006486233621` and shape estimates
`3.5719268914` and `6.4391475323`. R's corresponding estimates were
`3.4386838140` and `6.5323500559`. The reported public optimizations
used their own starting points.

All 16 Julia training fits were replayed with the same public training
settings. Each exported held score was identical to the public
score. The run took 56.547 seconds. The runner and both likelihood
terms for each endpoint, along with intercepts, shapes and trait
covariances, are under
`~/local-scratch/lanes/g36-mixed-poisson-gamma-julia/`. The coordinating
lane's independent replay of those endpoints gave maximum absolute
differences of `5.003e-12` for training and `1.478e-12` for held log
scores.

## 6. Tests of the Tests

The parent source refused the mixed marker vector, producing the
expected failing admission assertion. The regression then checks a
one-dimensional independent Laplace calculation at fixed training and
joint coordinates, centered-difference gradients on every parameter
with complete and masked cells, exclusion of the masked sentinel,
shape parameter order, and retained unsuccessful candidate and fold
rows.

## 7a. Issue Ledger

This report tracks the Julia candidate for the shared G36 model. The
R implementation and cross-engine grid comparison have a separate
owner in the manuscript project's rank ledger.

## 8. Consistency Audit

Inspected the complete and masked code paths, rank parameter counting,
trait-specific shape eligibility, unsupported covariance structures,
and the public shortcut. The 392-cell R replay fixed the intercepts,
both source covariance matrices and both Gamma shapes before finding
the conditional mode.

## 9. What Did Not Go Smoothly

The two optimizers reached different fitted points at rank `(0,1)`.
The R point replay establishes agreement on the likelihood at those
coordinates. Julia's independent fit is lower by 0.0197182 log units.

## 10. Known Residuals

The after-task structure check passed. The combined closeout
checker stopped on the missing gate ID in
`.unlazy/totoro-t4-p6-grid/GATES.md`, an existing ledger for another
study. Full package and release checks remain pending. The focused evidence
concerns rank selection and predictive score computation in the
scoped grouped model. It supplies no calibration study.

## 11. Team Learning

Memory receipt: the Julia routing manifest, the shared symbolic
alignment and archived Exponential grouped-rank checks informed the
mode, parameter layout and verification. Record the original group
kernel and effective ridge alongside the intercepts and trait
covariances to replay an endpoint.

Golden Set: the archived measured Gamma and count-response columns
make up the shared fixture. Exact file identity is retained in the
manuscript project's receipt.

## 12. Cross-Product Coverage

Covers IC and whole-group CV for the Poisson and Gamma log-mean mixture,
including the measured selector and both public fit shortcuts on the
shared fixture. This slice does NOT cover other mixtures containing
Gamma, uncertainty after rank selection, predictive calibration or
public release qualification.
