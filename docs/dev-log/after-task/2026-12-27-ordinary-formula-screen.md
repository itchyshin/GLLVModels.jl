# Formula screening in the ordinary Julia API

## 1. Goal

Screen wide and long binomial tables through `screen_gllvmTMB` before fitting.

## 2. Implemented

The quoted formula supplies fixed terms and latent ranks. A wide
`responses(...)` call uses response-specific fixed effects. In long
data the fixed effects follow the stated formula. Both use the
existing matrix and vector screening engines. Trial weights can come
from a column or a vector. A `cbind(successes, failures)` response keeps
the two columns distinct before validity checks.

## 3a. Decisions and Rejected Alternatives

Julia's long example uses `response = :response` and `&` for interactions.
The R example uses `trait = "response"` because the pinned screen still
uses `trait` as its selector. The R input column itself is `response`.
The existing Julia array calls keep their behavior. The open control
and table-selector changes in #2189 were left separate.

## 4. Files Touched

`src/r_api_screen.jl` adds the formula method to the existing
screening generic. `src/r_api.jl` loads it. The paired runner is
`tools/r_oracle/screen_design_report.R` and its Julia companion.
The README, diagnostics help and parity guide show the ordinary call.

## 5. Checks Run

All 2,883 formula checks passed across 13 matched cases and the
automatic-rank refusal. These cases include a categorical predictor,
reordered responses, a shared long intercept and a Poisson screen.
The 163 control and table checks, six unit-count guard checks and
15,172 existing array regressions also passed.

The pinned and naming-candidate R fixtures were byte-identical.
Both exact guides ran in clean sessions and reported rank four
of six in each layout. Julia's process had neither R nor Rscript.

All 39 Julia pages rendered locally. The audit checked the new help,
both layouts and 25 navigation targets. The existing 369-page R
candidate site passed its audit.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The two formula layouts report rank four and width six for the same
duplicated predictors when both include the intercept. Tests compare
all nine report tables, including missing values and units, on the
checked variants. The own-engine regression permutes invalid binary
responses and checks usable units against direct counts.

## 7a. Issue Ledger

Added a scoped ordinary-formula case for `screen_gllvmTMB`.
Both inventory deletion controls passed. The ledger has 959 cases
over 184 of 284 pinned keys.

## 8. Consistency Audit

The existing matrix and vector methods and the exact-name alias
remain available. The implementation uses StatsModels' fixed design
and the existing table assembly. The paired examples show the
different interaction syntax and preserve the design in both layouts.

## 9. What Did Not Go Smoothly

The naming candidate refused `response` as a selector on the R
screen. The example uses its existing `trait` selector with the
`response` column. Unparenthesized R-style colon expressions in a
Julia quote also parsed differently. The Julia example now uses
the StatsModels interaction operator. A follow-up probe also found
that the pinned screen refuses automatic ranks. Julia now refuses
`d = "auto"` on the formula screen and the paired test exercises it.

The pinned R screen recycled a validity vector in the unit
count. An interleaved invalid response fixture reports six usable
units for the first response, against five by direct count. R
reports five with the rows stacked by response. The Julia regression
returns five in both orders.

## 10. Known Residuals

Inclusion of unmeasured responses, fixed-design separation,
known groups and other formula structures need separate evidence.
The R row-order discrepancy remains a visible open case. The
native control and table selector, display and full Julia suites
also have remaining acceptance work.

## 11. Team Learning

Compare the actual fixed-design rank and width before checking
the rank-deficiency label. For invalid responses, compare usable
unit identities after permuting the input rows.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: wide and long, matched intercepts, trial weights,
success/failure pairs, dropped cells, unit order and rank labels.

## 12. Cross-Product Coverage

The paired calls cover the checked binary and multi-trial screens,
and the Poisson not-checked report. They compare all nine tables.

`does NOT cover`

All R model structures or controls, separation certificates, or the
full screen display and malformed-input parity.
