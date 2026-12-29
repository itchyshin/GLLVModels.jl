# Ordinary Julia response dispersion and temporal ordination selectors

## 1. Goal

Use response terminology for choosing fitted dispersion and expose the
temporal ordination component option where ordinary fitted calls support it.

## 2. Implemented

The ordinary Julia fitter accepts `disp_group = :response` for the
supported per-response dispersion routes. Existing `:species` calls
select the same model. The temporal `extract_ordination` accepts explicit
`:total` or `"total"`. Reconstructed states refuse mean and innovation.
Ordinary loading terms inside the checked temporal models report their
conditional scores as innovation and zero scores as the prior mean.

## 3a. Decisions and Rejected Alternatives

Normalize the new dispersion spelling at the ordinary formula boundaries
after the existing route guards. Keep the default, the shared and explicit
group choices, and the low-level fitter contracts. Return absent temporal
score fields as before, including when the caller specifies a valid component.

## 4. Files Touched

`src/formula.jl` and `src/r_api.jl` normalize the dispersion selector.
`src/temporal_methods.jl` implements the component selector. Two temporal
regression files and the truncated NB2 and temporal oracle scripts exercise
the contracts. API help and the paired count and temporal guides show the calls.

## 5. Checks Run

The live Julia dispersion oracle passed 48 checks. Separate wide and long
truncated NB2 fits use the same estimates and rate under either spelling.
Omitted dispersion still selects the per-response model in the checked wide
fit and a shared dispersion in the corresponding long fit. Missing-Gamma
tests check retained predictions under either spelling.

The live temporal suites passed 79 composition and 794 fit-receipt checks.
An additional scratch selector check passed eight assertions. The current
pinned R selector probe verifies both reconstructed state and ordinary
loading branches, including both tiers.

The strict Julia site passed 39 pages and 25 navigation targets, including the explicit selectors in the rendered parity, API and temporal pages. The updated Gamma guide's draws and rank rows agreed with the pinned bridge guide.

The full Julia test runs in four existing groups. The serial run was
stopped after reviewing the recorded suite durations. No serial suite pass
is claimed here.

## 6. Tests of the Tests

Compare omitted temporal scores with the explicit total output before
testing refusal or zero-score branches. An absent tier must still return
no scores. Check the two dispersion spellings both on the estimates and on
missing-response predictions. The opposite long and wide defaults help
detect a silent default change.

## 7a. Issue Ledger

There are 1,223 scoped cases for 271 pinned keys. The pinned export list
and both deletion controls passed. Reference R pin is
217a2e6b3408e050da44018af4387ef4a8a3dc96.
The Julia base is f2655ddc089f1619e3d5a03acbbef1c1f2571f16
with the local parity changes.

## 8. Consistency Audit

The reader sees `response` as the fitting-table selector and as the
per-response dispersion spelling. Use the dispersion spelling only on
the ordinary routes that already support separate groups. The temporal
comparison distinguishes measured scores at older shared coordinates
from tests of selector behavior on newly fitted objects.

## 9. What Did Not Go Smoothly

A reconstruction-specific refusal would have been too broad for ordinary
loading terms fitted alongside the temporal source. The pinned R probe
verified both branches. The earlier state examples established score
agreement at shared coordinates. One older independently optimized
latent-unique AR1 fixture has a different optimum, with a 0.27828
in-sample likelihood difference remaining visible in the test receipts.

## 10. Known Residuals

The temporal selector tests cover exact component spellings. Partial
matching and latent score mean designs are open. The dispersion alias
does not extend model admission for variational, low-level named or
covariate formula routes.

## 11. Team Learning

A help-page restriction can belong to one fitted result inside a method.
Test the absent tier and the composed ordinary tier before applying it
to the reconstructed temporal state.

Memory receipt: D-392, D-377, D-394 and the local GLLVM AGENT_LOG entry.
Golden Set: full rank-zero defaults, both response spellings, retained
Gamma predictions, absent temporal tiers and explicit component selection.

## 12. Cross-Product Coverage

The label `does NOT cover` applies to broader dispersion model admission,
unverified temporal score designs, or DRM.
