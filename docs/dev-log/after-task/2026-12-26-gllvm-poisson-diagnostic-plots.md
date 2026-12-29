# Poisson residual reports and count rootograms

## 1. Goal

Give the ordinary Julia Poisson fit the same residual, normal Q–Q and
rootogram workflow as the paired gllvmTMB example.

## 2. Implemented

The Poisson report uses the fitted response matrix `y` and numbers
cells down its columns. The Q–Q plot draws the residuals by response.
The rootogram draws the difference between the square roots of
observed and simulated bin frequencies. Counts above the requested
maximum are pooled. Either fix the fitted latent scores or simulate
new scores.

## 3a. Decisions and Rejected Alternatives

The positional Julia calls still return a residual matrix or simulation
summary. The plot and report calls use an explicit training matrix
keyword. R and Julia use their own repeatable random streams. A
fit-health summary reports the Julia convergence verdict.

## 4. Files Touched

`src/r_api_diagnostics.jl` contains the report and plotting methods.
`test/auto/test_poisson_diagnostic_reports.jl` exercises the public
calls. The R oracle and Julia comparison are under `tools/r_oracle`.
The paired guide, diagnostic reference, README and acceptance ledger
describe the verified calls.

## 5. Checks Run

The R oracle was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The 59 paired Poisson, 33 native Poisson and 104 Gaussian regression
assertions passed. Both exact tutorial blocks ran in fresh sessions
and rendered their Q–Q plots and rootograms. The Julia rootogram
was rasterized and inspected. The simulator added 13 paired checks
and passed 51 existing Julia checks. Both inventory deletion controls
passed.

## 6. Tests of the Tests

The tests compare CDF bounds cell by cell. For the conditional
rootogram they compare exact observed frequencies and pooled tails
and check the simulated means against the fitted Poisson
probabilities. The marginal comparison uses a conservative upper
bound on the standard error of the difference between the two
independent simulation means.

## 7a. Issue Ledger

The ledger has 267 scoped cases across 56 of 284 pinned keys. This
checkpoint adds Poisson report cases and a cross-engine case for
`simulate_site_trait`. The full inventory remains open.

## 8. Consistency Audit

The paired tutorial's largest Poisson CDF difference was 9.08e-6.
All 40 observed rootogram bin counts agreed. On the site-trait
fixture, both simulators returned the same deterministic rows and
reconstructed their own 192 generated values from the stored
two-tier scores and fixed predictors.

## 9. What Did Not Go Smoothly

The Poisson fit type does not provide its original response table on
the ordinary Laplace route. The worked example shows how to provide
the response matrix and its labels in fitted order.

## 10. Known Residuals

Weighted Poisson reports, other count families, simulation-rank
residuals and the complete Poisson health table still need coverage.
The R simulator returns a classed object with named truth scores.
Julia returns a named tuple with positional truth matrices. The
paired simulation check covers the deterministic and two-tier
designs, with no new Julia score accessor for the simulation result.

## 11. Team Learning

Compare count-plot data with the model before inspecting the render.
Exact observed counts test the grouping and tail bin. The predicted
probabilities give an independent target for the simulated frequencies.

Memory receipt: D-392. Golden Set: the one-axis log-link Poisson fit,
its four response panels with a pooled tail, and the two-tier
site-trait simulation with known generating values.

## 12. Cross-Product Coverage

The paired diagnostic fixture uses complete unit-weight Poisson
counts. The site-trait probe checks deterministic values and two
nonzero latent tiers with two fixed predictors.

`does NOT cover`

Other fit classes, the full package suite, the final two-site
acceptance gate, or work held under D-394 and the closing-run PRs.
