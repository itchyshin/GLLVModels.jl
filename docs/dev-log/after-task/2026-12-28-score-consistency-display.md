# Read the Gaussian score-consistency diagnostic

## 1. Goal

Give the ordinary Julia score-consistency diagnostic a readable text
report and exercise it through both supported formula layouts.

## 2. Implemented

`gllvmTMB_check_consistency(fit; format=:text)` reports the simulation
count, marginal-score test, flagged parameters, and mean scores. A
long Gaussian fit made with `keep_data=true` supplies the training
grid for the same native diagnostic. Existing array returns remain
available through the default format.

## 3a. Decisions and Rejected Alternatives

Pinned R refuses the checked Gaussian and Poisson fits before running
the check. Its separate S3 printer was checked with controlled reports.
The explicit Julia rule mirrors the fitted refusal. Julia's native
diagnostic uses standardized score means in its parameter flags. The
R printer describes raw score bias. The text names Julia's statistic
and displays the unavailable joint test.

## 4. Files Touched

The public report is in `src/r_api_consistency.jl`. The paired oracle
tests cover the public refusal, native calculation and text. The
paired guide and diagnostics reference teach the ordinary calls.

## 5. Checks Run

All 110 focused checks and 123 neighboring diagnostics passed. The clean R and Julia guide snippets ran in both layouts, and the local Julia site passed 39 pages and 25 navigation targets. The local R help page was checked.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local edits.

## 6. Tests of the Tests

Compare simulated scores before comparing the printed p-value.
The paired wide and retained long fits give the same native score
matrix and text. The tests distinguish a singular score covariance,
a missing marginal result, a controlled flagged result, and a fit
without retained data. A separate covariance likelihood checks the
first simulated score independently.

## 7a. Issue Ledger

There are 1,206 scoped cases on 262 of 284 pinned keys. Two cases
exercise the print row and one records the retained long route.
Both inventory deletion controls passed.

## 8. Consistency Audit

Pinned R and the response-naming candidate returned identical
fixture files. Simulation availability was checked using a fitted
TMB template and the public simulation route. The native Julia text
does not print the score matrix and does not claim interval
calibration.

## 9. What Did Not Go Smoothly

The initial Julia long test used quoted random-effect syntax, which
this ordinary Gaussian route refuses. The checked long call uses
`@formula(value ~ 1)`, `K=1`, and explicit response and unit
selectors. Controlled print tests set R's display precision
separately from the numeric fixture precision.

## 10. Known Residuals

The public R fits in this slice cannot produce a consistency report.
The controlled R printer comparisons establish presentation only.
The R ridge-path print draft is a separate ownership decision.
Full package gates remain open.

## 11. Team Learning

Check what each engine thresholds before copying a diagnostic label.
A raw bias and its standardized score can differ even when the
reported parameter names agree.

Memory receipt: D-392, D-394 and the local GLLVM AGENT_LOG entry.
Golden Set: paired complete layouts, actual template refusal, no
retention, singular score covariance, and controlled flagged scores.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to broad simulation calibration,
held plotting routes, and DRM.
