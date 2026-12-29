# Single Gaussian kernel formulas through gllvm

## 1. Goal

Fit the same single-kernel Gaussian models from wide and long tables
through the ordinary R and Julia fitting verbs.

## 2. Implemented

Quoted Julia `gllvm` formulas now admit one dense kernel term.
Measurement units and kernel groups are separate. The route resolves
the supplied matrix and its row labels, then uses Julia's existing
Gaussian source fitter. It accepts the latent, dependent, independent
and shared-variance forms and the legacy diagonal spelling.

## 3a. Decisions and Rejected Alternatives

A bare wide predictor gets one slope per response. Use `shared(x)`
for the common slope. The corresponding long formula uses bare
`x`. The new quoted grammar keeps the behavior of established
Julia formula routes. Fixed `rho` changes the off-diagonal entries
of the kernel while keeping its diagonal.

## 4. Files Touched

The quoted entry is in `src/r_api.jl`, with the kernel grammar
and table handling in `src/r_api_kernel_formula.jl`. The paired
oracle and local tests cover the fitted models, wide and long
layouts and invalid inputs. The API reference, paired tutorial and
README show the preferred calls.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The 54 paired checks cover the likelihood, residual SD, trait
covariance and slope. The 17 native kernel checks and 122
existing Gaussian, family-marker and formula-front-end checks
passed. A separate seven-check paired fixture
covers a rank-one latent term with a positive diagonal component
and fixed attenuation. The wide and long examples ran and
rendered in clean sessions.

## 6. Tests of the Tests

The native regression permutes the kernel matrix and its labels
together. The paired bare-wide regression checks all four slope
positions. It distinguishes this model from the five-coefficient
fit with a common slope. The long route rejects a kernel group
that changes between responses within one unit.

## 7a. Issue Ledger

The inventory has 285 scoped cases across 71 of 284 keys. The
new cases cover the single-kernel formula constructors,
including both legacy spellings, the public fitting route and
the wide slope distinction.

## 8. Consistency Audit

The tutorial's maximum paired difference was 9.60e-8. Its wide
and long calls agree within both engines once they specify the
same slope structure. The separate latent-plus-diagonal fixture
converged with positive diagonal components.

## 9. What Did Not Go Smoothly

The first tutorial used bare `x` on the R wide table while
comparing it with a common-slope long formula. Its likelihood
differed by 3.70. The revised tutorial uses `shared(x)` in both
wide calls, and the regression also checks the response-specific
wide model. The first extra diagonal fixture reached the
variance boundary in R. The separate interior fixture checks the
intended positive-diagonal comparison. The combined regression
run was stopped after the completed front-end tests, during
a later Poisson Hessian calculation.

## 10. Known Residuals

Kernel coefficients, multiple kernel terms on this public table
route, estimated attenuation and other response families remain
open. The new route takes a complete Gaussian table and fixed
kernel strength.

## 11. Team Learning

Check the number and layout of fixed-effect coefficients before
comparing optimization results. The response-specific and common
slope formulas describe different models even on the same table
and dense kernel.

Memory receipt: D-392. Golden Set: repeated measurement units,
explicit kernel order, shared and separate slopes, fixed rho, and
the interior latent-plus-diagonal fixture.

## 12. Cross-Product Coverage

Current evidence covers the checked fixed single-kernel terms in
ordinary complete Gaussian wide and long data.

`does NOT cover`

Automatic estimation of attenuation, additional structured families,
the full package suite, or the final publication gates.
