# Integrated-source simulation and simulation-rank diagnostics

## 1. Goal

Match the pinned R draws and simulation-rank diagnostics for
integrated Poisson count and Bernoulli cloglog detection fits
through the ordinary Julia API.

## 2. Implemented

Julia simulate returns one column per replicate in retained
measurement order. It redraws unit scores and unique effects on
training data by default. The conditional option holds the fitted
effects fixed. Fresh data use fitted effects for known units and
zero effects for unseen units. Simulation ranks and the Q–Q plot
reuse the same draws.

## 3a. Decisions and Rejected Alternatives

An explicit seed selects the existing Julia implementation of the
R statistical stream. The production path calls no R runtime.
A separate stream seeded with seed plus one breaks rank ties
after selecting response rows. Marginal draws preserve the
fitted loading orientation and fitted unit order.

## 4. Files Touched

The simulation method is in `src/r_api_isdm_simulation.jl`.
The rank and plot methods are in `src/r_api_diagnostics.jl`.
The native tests are in `test/test_isdm.jl`. The paired scripts
are `tools/r_oracle/isdm_simulation.R` and `.jl`. The API reference
and parity guide show the ordinary Julia calls.

## 5. Checks Run

The two R builds produced fourteen byte-identical tables.
All 95 paired assertions, 234 native tests and 133 exact-residual
regressions passed. The clean tutorials agreed on 9,000 draws
over 180 rows, with a maximum rank difference of 5.55e-16.
Both tutorial pages rendered. The local Julia site passed 58 source hashes, 39 pages and 25
navigation targets. The new paired guide, Julia help and existing
pinned R references passed.

R oracle: `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base: `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Julia reference main: `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The paired fixtures compare count and detection draws, retained
row order, known and new units, and the rank-zero, rank-one and
unique-variance fits. They check a response subset and rank
randomization separately. Four panels and all 177 plotted
quantiles match the R layers. The Julia SVG was inspected.

## 7a. Issue Ledger

Three scoped cases bring the ledger to 843 across 145 of 284
inventory keys. Another 139 have no scoped case. Both inventory
deletion controls passed.

## 8. Consistency Audit

Exact residuals remain the Julia default. The tests compare
simulation-rank reports with the values carried by the plot.
The paired tests also check the existing native RNG option and
that an explicit seed leaves Julia's default RNG unchanged.

## 9. What Did Not Go Smoothly

The independent optimizers chose opposite rank-one loading signs.
The signs imply the same covariance and assign the same normal
numbers to opposite effects. The revised comparison verifies
covariance first, then changes the loading and fitted score signs
together for the seeded comparison. The pure Julia sampler also
reproduced 1,074 pinned draws at the R fit coordinates.

## 10. Known Residuals

Other predictive plot types, fit classes and calibration studies
remain open. The final full package suites and both site builds
remain whole-goal checks.

## 11. Team Learning

Compare covariance and seeded assignment separately. A different
latent orientation can change an individual draw even when the
model covariance and conditional fitted predictors agree. The
DRM lane received the checked example.

Memory receipt: D-392, D-394 and the GLLVM routing manifest.
Golden Set: rank zero, rank one, unique variance, dropped rows,
unseen units and ranks by response and observation family.

## 12. Cross-Product Coverage

The checked scope is integrated Poisson and Bernoulli cloglog
simulation and simulation-rank diagnostics.

`does NOT cover`

Predictive densities, grouped-statistic panels, rootograms,
other fit classes or simulation-based calibration.
