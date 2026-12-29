# Ordination score covariance display

## 1. Goal

Identify which uncertainty the ordinary Julia ordination report uses.

## 2. Implemented

`ordination_uncertainty(fit; format = :text)` names the selected tier,
latent axes and covariance calculation. The usual named tuple and its default
covariance are unchanged. Use `parm_uncertainty = false` to hold the fitted
parameters fixed.

## 3a. Decisions and Rejected Alternatives

Pinned R describes its output as conditional on fitted parameters. Its
numbers match the inverse of the full joint precision in these fixtures.
The Julia text describes the covariance it actually returns. It reports
nonfinite entries when the existing warning signals unavailable curvature.

## 4. Files Touched

The ordinary method lives in `src/r_api_twolevel_scores.jl`. Both oracle
scripts cover the text alongside the public arrays. The guide uses the
same Gaussian data for both formula layouts and links from API help and
the README.

## 5. Checks Run

All 202 focused checks and 154 ordination regressions passed. Both tutorial snippets ran, and the Julia site passed 39 pages and 25 navigation targets. The rendered Julia guide and the existing local R reference were checked.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local edits.

## 6. Tests of the Tests

Check both covariance modes against separate precision inverses.
Fit one and two latent axes, check the unit and replicate tiers, and
align axis signs before comparing off-diagonal entries. Controlled
unavailable curvature checks the warning and report separately.

## 7a. Issue Ledger

There are 1,201 scoped cases on 260 of 284 pinned keys. Two cases
exercise the print row. One new case verifies the covariance modes.
Both deletion controls passed.

## 8. Consistency Audit

The pinned R and response-naming candidate produced identical output
files. The clean tutorial displays 36 units and 144 observation records.
Existing ordination tests still exercise the default data return.

## 9. What Did Not Go Smoothly

The pinned R print wording describes the narrower covariance. Inverting
just the random-coordinate block yields smaller variances on both tiers.
The guide records that difference so readers can select the intended mode.

## 10. Known Residuals

R's existing print wording is unchanged. These checks cover the selected
replicated Gaussian routes. Interval coverage and the full package gates
remain open.

## 11. Team Learning

Validate the precision block behind an uncertainty label. A finite
covariance or a matching display cannot establish the conditioning.

Memory receipt: D-392, D-394 and the local GLLVM AGENT_LOG entry.
Golden Set: wide and long formulas, both tiers, signed rank-two covariance,
and unavailable curvature.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to interval coverage,
held plotting functions and DRM.
