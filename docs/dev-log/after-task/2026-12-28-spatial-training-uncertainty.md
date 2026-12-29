# Fixed-effect uncertainty for Gaussian spatial fits

## 1. Goal

Match pinned gllvmTMB training prediction standard errors and fixed-effect
covariance through ordinary Julia calls on the three checked mesh formulas.

## 2. Implemented

Use `predict(fit; se_fit=true)` for training prediction standard errors and
`vcov(fit)` for the fixed-effect covariance. Julia also accepts
`var"se.fit"=true` with the dotted output name, and `vcov(fit; corr=true)`
returns the fixed-effect correlation matrix. Training prediction defaults and
native matrix-fit methods retain their behavior.

## 3a. Decisions and Rejected Alternatives

The uncertainty calculation uses the fixed-effect block of the full observed
information. Holding the spatial and residual covariance parameters fixed
misses some entries. For latent spatial fits, the likelihood absorbs the
common precision scale into the loadings before calculating observed
information. The calculation first checks the fitted likelihood and requires a
positive definite Hessian. Failed or unidentified uncertainty returns a
warning and missing numerical information as NaN.

## 4. Files Touched

The ordinary spatial formula adapter includes a new inference file. The R
and Julia oracle scripts exercise the public calls. The Julia guide and the
R naming candidate article explain the training quantities. The R runtime
source stays at the frozen pin.

## 5. Checks Run

The paired Julia script passed 354 checks across the three spatial modes.
The comparison uses the pinned runtime and the R naming candidate in both
layouts. Another 62 native spatial checks passed. The exact clean guide
examples agree within 2.50e-8 over 16 point prediction, standard error and
covariance values.

The Julia site passed 39 rendered pages and 25 navigation targets.
The R article appears in the rebuilt 369-page site. Both rendered tutorials
show the tested calls and the Julia site carries all three checked fixtures.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

The shuffled training panel checks response order before comparing standard
errors. Conditional and fixed-only predictions share the same coefficient
standard errors even when their means differ. The tests also check duplicate
SE options, fresh-data refusal, a capped Julia fit, a latent fit that loses
identification at zero loadings, and the pinned R missing-covariance state.

## 7a. Issue Ledger

Two scoped cases extend the existing predict and vcov method keys. The
inventory now has 1,115 verified cases on 220 of 284 keys. Row deletion
controls passed.

## 8. Consistency Audit

The sparse covariance calculation uses the same likelihood as each checked
fit. The numerical review found a weak independent-field direction while
the fixed-effect block remained stable at the same fitted coordinates.
Matrix entries are compared in coefficient order after checking the
response labels in Julia and the corresponding R coefficient names.

A separate profile pilot reoptimized all nuisance parameters at four shared
coefficient values. The two engines' constrained deviances agree within
2.25e-12. The R interval endpoints reach deviances of 2.71856 and 2.71575,
while the nominal cutoff is 2.70554. No ordinary spatial profile method
was added in this change.

## 9. What Did Not Go Smoothly

The first rank-one R comparison missed the covariance tolerance even though
the likelihood differed by 2.93e-9. Both R runtimes converged closer to the
same range estimate after using 12 starts, eight optimizer passes and
a tighter BFGS tolerance for that fixture. The paired tolerances stayed fixed.

## 10. Known Residuals

The checked fits have a complete training grid and fixed spatial strength.
Fresh prediction SEs are refused. Ordinary spatial profile intervals,
uncertainty for estimated spatial strength, and augmented or non-Gaussian
spatial terms remain open. Full Julia test suites were outside this local
checkpoint.

## 11. Team Learning

Check the fixed-effect block of the observed information before reusing a
conditional GLS covariance. At selected profile coordinates, compare the
constrained objective separately from the reported interval endpoints.

Memory receipt: D-392.
Golden Set: complete wide and long Gaussian training fits, a shared labelled
mesh, three spatial modes, and keyed estimates, standard errors and covariance.

## 12. Cross-Product Coverage

The verified scope is the checked complete standalone Gaussian mesh models
with fixed rho = 1. Both R and Julia training SEs refer to fixed effects.

This check does NOT cover prediction intervals or uncertainty in the spatial field.
