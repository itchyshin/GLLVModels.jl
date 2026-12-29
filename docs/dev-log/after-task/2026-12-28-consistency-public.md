# Ordinary GLLVM score consistency diagnostic

## 1. Goal

Verify the consistency diagnostic on ordinary fitted Gaussian and
Poisson models while preserving the native Julia score calculation.

## 2. Implemented

Julia's ordinary complete wide Gaussian fit can now run
`gllvmTMB_check_consistency(fit)` with the retained response
intercepts. Explicit `rule=:gllvmtmb` reproduces the pinned template
refusal on the checked Gaussian and Poisson routes. The positional
Gaussian check keeps its existing defaults.

## 3a. Decisions and Rejected Alternatives

The pinned TMB template returns its observed responses when asked
to simulate. The separate public R simulator draws new responses on
the same fitted objects. Julia's native Gaussian diagnostic draws
new latent and observation values at the fitted parameters and
evaluates their marginal scores. The two API choices retain these
separate behaviors.

## 4. Files Touched

`src/diagnostics.jl` shares the native score calculation with the
ordinary adapter in `src/r_api_consistency.jl`. The paired oracle
scripts, diagnostics help, and parity guide exercise the new call.
The README links to the paired example.

## 5. Checks Run

All 50 focused assertions passed. The pinned and candidate R fixtures
match byte for byte. The Gaussian and Poisson fits match the pinned
likelihoods, and the direct numerical derivative checks seven entries
of the first simulated Gaussian score. Both exact guide examples ran.
Julia returned a 12 by 7 score matrix and the 0.758994 marginal
p-value on the guide fixture. The 14 targeted positional and input-guard assertions passed.
The existing R reference page was available. The local Julia site passed 39 rendered pages and 25 navigation targets. The paired refusal and native example render in the guide.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.

## 6. Tests of the Tests

Try too few replicates and toggle the estimate argument. Pinned R
reports its simulation problem first. Check that the public simulator
still returns a fresh draw on the same fit. Rebuild the first Julia
replicate from the supplied seed and compare its score with the
numerical derivative of a dense Gaussian likelihood.

## 7a. Issue Ledger

One scoped case brings the inventory to 1,154 cases on 228 of 284
keys. The pinned name inventory and both deletion controls passed.

## 8. Consistency Audit

The native scores use the fitted mean as well as the fitted loading
and residual covariance. The ordinary call uses the retained design
when it is the response-intercept design. The positional call keeps
its earlier explicit-design validation. The existing kernel
diagnostic in the closing run stays outside this change.

## 9. What Did Not Go Smoothly

The first dense score check placed the log residual SD after the
loadings. Correcting the checked coordinate order made all seven
derivatives agree. The wider regression batch exceeded its time
estimate and was stopped. The focused positional checks were
rerun separately.

## 10. Known Residuals

Native score simulation here covers a complete wide Gaussian
response-intercept fit with one latent tier. The explicit R mode is
evidenced on three fitted cases, including a Gaussian fit with
standard errors disabled. Joint re-estimation, additional native
models, and the broader package suite remain open.

## 11. Team Learning

Exercise both the internal and public simulation paths before
interpreting a diagnostic refusal. Check the first score at known
fitted coordinates before drawing an inference from the aggregate
p-value.

Memory receipt: D-392 and the local 2026-12-28 AGENT_LOG entry.
Golden Set: same-data Gaussian and Poisson fits, skipped standard
errors, template and public simulation, and independent marginal scores.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to the Julia native Poisson
score check, arbitrary Gaussian designs, incomplete response grids
and joint re-estimation.
