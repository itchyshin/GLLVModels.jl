# Simulation for Gaussian relationship fits

## 1. Goal

Verify seeded training and fresh simulation and conditional simulation ranks
for the ordinary Gaussian relationship formulas.

## 2. Implemented

Julia now draws Gaussian responses from fitted source models. Training
draws can keep fitted source effects or redraw them. Fresh rows use their
conditional predictions. The residual and Q–Q methods accept explicit
simulation ranks.

## 3a. Decisions and Rejected Alternatives

Seeded conditional draws use the observation-normal stream in fitted row
order. The marginal Julia path factors the fitted response and source
covariances and applies their product to independent normal innovations.
The marginal checks compare the modeled covariance separately from the
realized seed trajectories.

## 4. Files Touched

Updated Gaussian source simulation, ordinary diagnostic dispatch, paired
oracle scripts, the structured simulation guide, and the parity ledgers.

## 5. Checks Run

The two pinned R builds returned 40 byte-identical tables. The eight
fits cover phylogenetic independent, dependent and latent-plus-unique
covariance and animal dependent covariance in both layouts. Julia passed
all 312 simulation and rank checks and 440 existing residual and Q–Q checks.
Both clean guides ran. Their 1,280 conditional draws differ by at most
9.91e-7, and all 128 selected row keys agree, with ranks within 5e-16.

## 6. Tests of the Tests

The R checks replay the observation draws directly from the fitted mean
and SD. The rank checker draws uniforms separately with seed plus one.
The marginal test compares the covariance induced by the Julia factors
with a matrix independently reconstructed from the R fit.

## 7a. Issue Ledger

Expands the simulation, residual and Q–Q evidence for complete Gaussian
relationship fits. The inventory now contains 1,359 verified cases across
275 of 284 pinned keys. Nine keys remain with their existing owners.

## 8. Consistency Audit

The reference long inputs are reversed before fitting, so both engines
attach the seeded observation draws to the same fitted rows. The fresh
fixture repeats a prediction row and checks that its two simulated draws
remain independent.

## 9. What Did Not Go Smoothly

Reordering the output of a seeded simulation would assign the original
observation draws to different rows. The updated oracle fits the reversed
input explicitly.

## 10. Known Residuals

Julia and R assign the marginal innovations through different fitted
factor representations. The native Julia draws match the marginal
covariance on the checked models. Seed-for-seed agreement is established
for conditional draws and conditional ranks.

## 11. Team Learning

Match the fitted row order before testing seed trajectories. Identical
conditional means on keyed rows alone cannot establish the same draws.

## 12. Cross-Product Coverage

The checked references are native R and the local naming build.
This slice does NOT cover R JuliaCall, predictive interval calibration
or additional structured Gaussian fit classes. The integrated suite and
both final documentation builds remain pending.
