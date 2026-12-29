# Fitted training frames and response names

## 1. Goal

Recover the fitted measurements and fixed-effect formula from ordinary
Julia accessors. Teach the shared response names in both languages.

## 2. Implemented

Julia exposes `modelframe(fit)` and `terms(fit)` for the checked
Gaussian routes. An ordinary long Gaussian formula fit can save its
measured rows, fixed terms and applied design with `keep_data=true`.
Wide Gaussian fits recover measured rows from their fitted grid.

## 3a. Decisions and Rejected Alternatives

The long fit retains the original response labels and predictor values
when requested. Its numeric design keeps the contrasts used for
fitting. Omitting `keep_data` preserves the existing default. Both
packages teach `responses(...)` for wide tables and `response` and
`unit` for long tables. Earlier spellings remain compatible.

## 4. Files Touched

The fitting and accessor changes are in `src/formula.jl` and
`src/r_api.jl`. The Julia API reference, parity guide, Coming from R
page and paired tutorials show the fitted-frame workflow. The Julia
theme adjusts the compact navigation for article pages. The R
candidate regenerates the shared response helper and fitted-methods
reference pages from their R help source.

## 5. Checks Run

Both pinned R gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96` and the R response-naming
candidate passed the matched Gaussian checks. Julia passed 27 frame,
contrast and term checks, 54 wide design and residual-count checks,
and 65 native formula checks. The inventory passed both deletion
controls. The two Gaussian tutorials executed and rendered, with
R and Rscript absent from the Julia process's PATH. The strict local
Julia site passed eight source hashes, 39 rendered pages and 25
navigation targets. Two R candidate reference topics were regenerated
and rendered locally.

## 6. Tests of the Tests

The masked long Gaussian fixture compares the measured rows, factor
values and fixed design against R. Mutating a returned frame leaves
the fitted copy intact. The complete long Gaussian fixture checks that
retention preserves the original likelihood and design. Julia refuses
the new retention option on a tested non-Gaussian formula route.
In disposable copies, the navigation audit caught a missing Quick Start
page and a renamed fitted-frame heading.

## 7a. Issue Ledger

The active ledger has 174 scoped cases touching 34 of 284 keys. The
frame and terms checks apply to the fitted classes and formulas in
the Gaussian fixtures. Full parity remains open.

## 8. Consistency Audit

The measured rows and fitted design agree with R in the paired
Gaussian fixtures. The R reference orders `responses(...)` first
and the compatibility example returns TRUE. Both R markers and the
formula parser have the same bodies and formals as the already
tested candidate. Local Chrome verified the Julia compact menu opens
and closes at 1440 pixels. At 390 pixels the new formula fits without
horizontal scrolling.

## 9. What Did Not Go Smoothly

The generated local R alias page redirects to the published site.
The local check used the canonical shared help page directly. The
Julia browser check also found clipped desktop navigation controls
and a formula example that scrolled on a narrow phone.

## 10. Known Residuals

Replay of a saved call and retention across other model classes
remain open. The standard Julia result uses Julia table and formula
types. Exact R formula environments and table metadata remain open.
The full package test suites and final full-inventory site gates
remain open.

## 11. Team Learning

Run paired tutorials from isolated processes. Verify the generated
navigation links and inspect the actual page at desktop and phone
widths. Check generated redirects before using a screenshot as
evidence of a local change.

Memory receipt: D-392 records the preferred response terminology
and compatibility policy. Golden Set: complete and masked fitted
data, retained factor contrasts, legacy refusal and mutation checks.

## 12. Cross-Product Coverage

The evidence covers complete, masked and diagonal wide Gaussian
fits and ordinary long Gaussian formula fits with opt-in retention.

`does NOT cover`

Other families and fitted classes, arbitrary transformed predictors,
full R object metadata, and replay of the retained fitted call.
