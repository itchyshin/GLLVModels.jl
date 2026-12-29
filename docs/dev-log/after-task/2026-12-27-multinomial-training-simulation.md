# Seeded multinomial training simulation

## 1. Goal

Match the pinned R training simulator through the ordinary Julia
formula fit for a single unordered outcome with fixed effects.

## 2. Implemented

`simulate(fit; nsim, seed)` returns a matrix with one column per
replicate. Rows follow the fitted contrast links. A baseline draw gives
a block of zeros. A nonbaseline draw sets its category's contrast to one.
The include policy retains the full block for an unmeasured outcome
and marks those entries missing. Measured rows with zero likelihood
weight still receive simulated outcomes.

## 3a. Decisions and Rejected Alternatives

Pinned R uses one weighted categorical draw per observation. Julia
uses its existing fit-local R uniform stream with the same probability
order, including ties. The alternative of drawing independent binary
contrasts can produce more than one category per observation.
A fitted categorical draw uses a single uniform instead.

## 4. Files Touched

The public method and its help are in `src/r_api_multinomial.jl`.
The source and sampling contract are recorded in the multinomial
simulation stream decision. The paired oracles are
`tools/r_oracle/multinomial_simulation.R` and `tools/r_oracle/multinomial_simulation.jl`.
The README, API reference and parity guide link or show the example.

## 5. Checks Run

All 74 Julia assertions passed against identical pinned and
naming-candidate R fixtures. These include 14 seed-sequence comparisons
and 60 public fit and simulation checks. The native matrix, formula
and weighted fit regressions passed 65, 251 and 179 assertions.
Both exact guide blocks produced the same contrast matrix in clean
sessions. Julia ran with R absent from PATH.

The local Julia site rendered 39 pages. Its navigation audit verified 25
linked pages. The rendered guide includes both seeded simulation examples. The
unchanged local R naming-candidate site passed its source and page
audit across 369 rendered pages.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The fixed-probability oracle covers ties, zeros and vectors of more than
200 categories, apart from the public fit. It also tests two distinct
inputs that round to the same weight after normalization. Shuffled unit order and a
retained unmeasured outcome test which fitted observations receive
each successive uniform. A single-replicate call must match the first
column of the longer call.

## 7a. Issue Ledger

Three scoped cases record seeded draws, masking and the fresh-data
refusal. The inventory has 912 verified cases across 175 of 284 pinned
keys. Both deletion controls passed. The all-zero effective fitting
case still needs an owner decision.

## 8. Consistency Audit

R's public simulation was compared with an independent categorical draw
from its fitted probabilities. Both packages produce the same observed
contrast matrix at the checked seeds. Tests compare unit and category
keys before the draws, and separately exercise conditional and marginal
calls on the fixed-effect fit.

## 9. What Did Not Go Smoothly

The naming-candidate R oracle required an explicit response column
selector. The same long formula worked with the default trait selector
in pinned R, then with `response = "response"` in the naming candidate.
After supplying it, the fixture files matched byte for byte.

## 10. Known Residuals

Latent and fresh-data multinomial simulation remain unavailable on the
Julia route. The next probe found that pinned R's exact quantile report
marks measured contrasts `unsupported_family`. Its simulation-rank
report uses a separate tie stream, with the selected contrast rows
taking their uniforms in report order.

## 11. Team Learning

Independent categorical draws from supplied probabilities separate
seed order from fitting differences. A direct tied-probability check
catches any change to category ordering.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: tied and skewed probabilities, shuffled units, two
response policies and mixed observation weights.

## 12. Cross-Product Coverage

The evidence covers the checked fixed-effect training draws, including
the retained contrast shape, weight behavior and fresh-data refusal.

`does NOT cover`

Random-effect simulation, general interval coverage or the residual
API on multinomial fits.
