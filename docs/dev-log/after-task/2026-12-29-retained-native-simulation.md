# Seeded training simulation on retained fits

## 1. Goal

Simulate ordinary retained Poisson, grouped binomial, NB1, NB2,
and Gamma responses in the fitted row order.

## 2. Implemented

The Julia simulator keeps fitted latent scores for conditional
draws and redraws the latent tier by default. It returns one
column per replicate. The fitted mask and grouped binomial
trials determine which draws are returned. The explicit seed
uses the same random stream as the pinned R simulator.

Ordinary retained fits without a supported refit route give an
actionable update error, including for deferred evaluation.

## 3a. Decisions and Rejected Alternatives

Seeded marginal draws depend on the fitted unit order and axes.
Specify `level_order` and `loading_signs` to align independent
fits. An explicitly seeded call preserves Julia's caller RNG.
The default number of draws is one, which still returns a matrix.

## 4. Files Touched

The methods are in `src/r_api_count_missing.jl`. The paired
checks are in `tools/r_oracle/retained_native_simulation.{R,jl}`.
Native regressions are in `test/auto/test_retained_latent_scores.jl`.
The README and parity guide link and show the retained workflow.

## 5. Checks Run

Pinned gllvmTMB `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and the R naming candidate produced 85 byte-identical files, with
36,432 finite draws. Julia passed 790 paired and 56 native
assertions. The two copied conditional examples agree exactly on
all 2,130 finite draws. The two clean marginal calls have the
same shape and missing positions. They use independent unit
ordering and loading orientation. The separate paired check
aligns both before comparing seeded marginal draws.

The strict local Julia site passed 39 pages, 26 navigation
routes and 679 exact inputs. The retained local R site still
matches 369 HTML pages and 382 exact inputs.

Receipts are in `../gllvm-runtime/retained-sim-julia-1229/` and
`../gllvm-runtime/retained-native-sim-1229/`.

## 6. Tests of the Tests

The paired cases check draw prefixes, both missing policies and
rank two. They verify mask placement after random-number use.
The grouped binomial include example consumes a draw with one
trial at a masked response. A measured row retains its actual
trial total.

## 7a. Issue Ledger

Training simulation and the scoped ordinary update refusal each
have a tested entry. The two ledger deletion controls passed.

## 8. Consistency Audit

The guide explicitly uses the include policy in both languages
to show identical retained dimensions. With drop, an unmeasured
wide unit is omitted from the latent draw stream. The long
route retains its fitted unit level in that stream.

## 9. What Did Not Go Smoothly

The unaligned marginal guide differs at 869 finite positions.
Fixed R coordinates and the fitted axis signs separate stream
order from the independent fits in the paired oracle.

## 10. Known Residuals

Fresh simulation, variance from refitting, and the full
candidate test gate remain open. The update check covers ordinary
fits. Prior-table replay has a separate validation route.

## 11. Team Learning

Compare fitted row order and the missing mask before comparing
draw values. A start-to-end seed comparison needs the fitted
factor order, axes, and mask policy.

## 12. Cross-Product Coverage

The scope label `does NOT cover` applies to fresh simulation,
additional fitted formulas and DRM.
