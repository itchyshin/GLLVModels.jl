# Rank eligibility, continuous responses and temporal replay

## 1. Goal

Extend the ordinary Julia workflow to matched Beta, Gamma and temporal
models. Give users explicit R-equivalent rank and exposure choices while
preserving Julia's defaults.

## 2. Implemented

Rank sweeps accept AICc as a criterion and can exclude a candidate with
a confirmed non-positive-definite Hessian. Quoted wide formulas now fit
Beta and Gamma responses and accept Poisson exposure. The ordinary
`gllvm` call also fits long Gaussian temporal panels and can replay a
temporal model with `update`. Shared-residual wide Gaussian fits now accept
missing measured values and keep their positions in simulated draws.

## 3a. Decisions and Rejected Alternatives

Julia keeps its unit-count BIC by default. Cell-count BIC and AICc are
explicit choices. The Hessian check is opt-in. An unavailable Hessian
does not disqualify a candidate. Julia keeps shared Gamma dispersion
by default. Use `disp_group = :species` to fit one shape per response,
as in the R comparison. When a Poisson exposure changes at fitted units,
`modes = :training` keeps the original scores as R does.

## 4. Files Touched

`src/model_selection.jl`, `src/r_api.jl`,
`src/formula.jl`, `src/temporal_fit.jl` and
`src/temporal_methods.jl` contain the runtime changes. The paired scripts
under `tools/r_oracle`, the native rank and formula tests, the API
reference, the temporal and rank guides, and the acceptance ledger
record the cases.

## 5. Checks Run

Pinned gllvmTMB is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The two Gaussian rank fixtures passed 45 Julia checks, and the native
rank cases passed 66 with the warning check. The pinned R adverse rank
test passed 8. The Beta and Gamma comparisons passed 29 and 32 checks. The Poisson
exposure check passed 15. The temporal fit, replay and forecast passed
40 checks, and the composed temporal and formula regressions passed
61 and 65, respectively. The combined long and wide Gaussian
missing-response test passed 29 checks. The strict Julia site rendered
39 pages and passed the reader audit. Both Gaussian tutorials ran and
rendered at the checkpoint. The
weighted Poisson follow-up passed 14 Julia comparisons and the R checks.

## 6. Tests of the Tests

Controlled rank summaries verify that a confirmed non-positive-definite
Hessian can disqualify the best raw AIC row and that a missing Hessian
stays eligible. Real Gaussian rank tables verify AICc and both BIC
conventions. Exposure tests separate refitting scores from keeping
training scores. The modified temporal data give a different likelihood.
R and Julia refuse incomplete temporal forecast panels. The Gaussian mask
case verifies that every draw retains the same ten unmeasured cells.

## 7a. Issue Ledger

The ledger has 127 scoped cases touching 29 of 284 pinned keys. The
parity goal stays open. The protected PRs and D-394 plot hold stay
outside this change. The rank check covers
Hessian-based winner eligibility, with the native Julia nonmonotonicity
guard still in place.

## 8. Consistency Audit

The Gamma wide default reproduces Julia's matrix default. On the
per-response Gamma fit, the conditional probability difference is
within 8.73e-6. At retained Poisson units with replacement exposure,
the log-scale prediction difference is within 1.47e-5. The AR1
forecast differs by less than 1e-6 in both means and standard deviations.
On the weighted Poisson fixture, fitted conditional link means differ by
2.16e-5 or less. Both engines refuse ordinary likelihood criteria and
count all 400 cells when Julia is given the response matrix.

## 9. What Did Not Go Smoothly

The initial wide Gaussian contract refused missing cells. Its long
counterpart already fits an explicit grid of measured and unmeasured
responses and can predict those missing training cells. The independent
review also found that a trailing keyword could override the selected
temporal formula or response label. The ordinary call now checks the
selectors before forwarding options. A temporal replay can supply the
starting point explicitly, including for a zero-iteration replay.

## 10. Known Residuals

The forecast check is temporal-only and unreplicated. The Julia rank
sweep retains its own guard against a higher rank with a materially
lower likelihood. Prior-table R replay and a complete pass over the
model-class inventory are still open.

## 11. Team Learning

Use a frozen fixture with finite dispersion to test fitted response
distributions. Determine whether the two prediction calls reuse or
refit scores before comparing a changed exposure.

Memory receipt: D-294 specifies exact pins and D-392 governs naming and
compatible defaults. Golden Set: confirmed false and unavailable
Hessians, changed exposure, and incomplete forecast panels were checked.

## 12. Cross-Product Coverage

The missing-response comparison covers the shared-residual Gaussian
model in both input forms.

`does NOT cover`

Prior-table replay, other future series,
structured rank sweeps, and broader offset and mask cases remain open.
Quoted wide weighted fitting and a common Wald refusal remain open.
