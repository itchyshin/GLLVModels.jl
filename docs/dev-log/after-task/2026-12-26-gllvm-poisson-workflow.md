# Matched Poisson fitting and prediction

## 1. Goal

Fit the same one-axis Poisson model on the same counts in R and Julia.
Compare predictions and diagnostics and preserve existing fitting calls.

## 2. Implemented

The Julia formula and legacy matrix fitters are checked against the same
pinned R model and 400 retained response rows. The two drivers align
predictions by unit and response. They verify fixed and conditional
predictions on both scales, deterministic Pearson residuals, conditional
cumulative probability bounds, convergence, and error handling.

## 3a. Decisions and Rejected Alternatives

Use the observed training data in each engine and an explicit choice of
prediction scale. Measure the fixed predictor with the latent contribution
set to zero. Compare cumulative probabilities and validate each
randomized draw against its own bounds. Older fitting calls remain
available while the rest of their input and post-fit surfaces are tested.

## 4. Files Touched

The drivers are `tools/r_oracle/poisson_checkpoint.R` and
`tools/r_oracle/poisson_checkpoint.jl`. The result is recorded in the
parity inventory, its [Poisson checkpoint](../../design/r-julia-api/poisson-checkpoint.md),
and the Poisson acceptance ledger.

## 5. Checks Run

The reference is R 4.5.3 with gllvmTMB at
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. Julia 1.13.5 runs
the local public interface based on `f2655ddc`. Both processes completed.
The largest conditional fitted-mean difference was 0.000119 counts.
The largest difference across conditional cumulative probability bounds
was 0.00000908. The inventory still catches single deleted R export and
S3 method rows.

## 6. Tests of the Tests

Conditional and fixed means differ on this fixture. The Julia test refuses
two unsupported prediction choices. The R check rejects the misleading
position of a response-type string and confirms the Pearson refusal.
Julia's inferred diagnostics have explicit availability assertions.

## 7a. Issue Ledger

The test closes this matched Poisson cell. The variance, inference and
post-fit contracts for other classes remain in the full parity inventory.
Existing closing-run PRs and the plot hold remain with their owners.

## 8. Consistency Audit

Both engines fit per-response intercepts, a log link and a rank-one
shared latent covariance with its unit diagonal disabled. The comparison
uses covariance rather than signed loadings. Both models report convergence.
Each probability-bound check uses its own conditional predictions.

## 9. What Did Not Go Smoothly

The R residuals method refuses Pearson residuals. The R script evaluates
the Pearson formula from R's own fitted means and compares it with the
public Julia method. The public randomized-quantile residuals remain
verified independently.

## 10. Known Residuals

R and Julia have different default prediction scales. Julia reports
gradient and Hessian verdicts as unavailable for this Poisson fit through
its generic diagnostic table. More model variants and a complete
replacement for the older Julia fitter remain open.

## 11. Team Learning

Align rows by identifiers and keep the link and response scales explicit.
Confirm the exact meaning of a population prediction before comparing it.

Memory receipt: D-294 and D-392 govern exact pins and parity decisions.
The maintained family parity fixture, source reads, and local preflight
established the tested contract.

Golden Set: matched predictions, incompatible arguments, disabled
random effects, and the native R Pearson refusal are checked.

## 12. Cross-Product Coverage

The tested case is complete, unweighted training data with one latent
axis, one observation per response and unit, and per-response intercepts.
Open cells include new units, offsets, covariate predictions, higher
ranks, and other response families.
<!-- Report validator marker: does NOT cover -->
