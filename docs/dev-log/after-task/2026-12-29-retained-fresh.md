# Fresh point predictions from retained fits

## 1. Goal

Predict link or response values for a stacked fresh table from
ordinary retained Poisson, grouped-binomial, NB1, NB2 and Gamma fits.

## 2. Implemented

The Julia method accepts the table positionally or through
`newdata`. It uses the fitted response intercept and adds a known
unit's loading-by-score contribution for conditional predictions.
Unknown and missing unit labels use fixed effects. Plain training
predictions still return a response-by-unit matrix.

## 3a. Decisions and Rejected Alternatives

Julia keeps its response-scale default. The paired documentation
gives an explicit scale in both languages. Use `re_form = :zero`
for fixed effects alone. A fixed-effects query can omit the unit
column. The R table format preserves supplied columns, with the
computed `est` column last.

## 4. Files Touched

The retained prediction methods are in `src/r_api_count_missing.jl`.
The paired oracle is `tools/r_oracle/retained_fresh.{R,jl}`.
The native regression is `test/auto/test_retained_latent_scores.jl`.
The parity guide and README show the ordinary wide and long calls.

## 5. Checks Run

Pinned gllvmTMB at `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and the naming candidate agreed exactly on 1,800 finite estimates
over nine fitted cases. An independent fixed-effect and latent-score
calculation reproduced those predictions within 2.89e-15.

Julia passed 11,813 paired and 48 native assertions. Across the
1,800 matched finite estimates, the maximum absolute gaps were
3.19e-6 on the link scale and 2.28e-5 on the response scale.
The exact copied wide and long guide calls agree at nine keyed
positions within 5.19e-6. The strict Julia site passed 39 pages,
26 navigation routes and 679 exact inputs. The 369-page R site
still matches 382 inputs. The ledger deletion controls passed.
Receipts are in `../gllvm-runtime/retained-fresh-1229/`.

## 6. Tests of the Tests

The held-out rows are reordered and contain repeated keys, a
partly measured fitted unit, a wholly unmeasured unit and a new
unit. The supplied outcome and existing estimate are decoys.
The test preserves each supplied field other than the replaced
estimate, and checks that a missing response keeps its row.

## 7a. Issue Ledger

The ordinary retained fresh-point prediction case has its own
entry. The separate raw Poisson JuliaCall training view still
uses its own admission rule. New-data standard errors remain open.

## 8. Consistency Audit

Known-unit predictors use the retained modes. Those modes use
the original trial totals for grouped binomial. A fresh grouped
binomial response prediction is a probability, independent of
whether the new table carries a trial total. The paired comparison
uses fitted labels and the original incoming row order.

## 9. What Did Not Go Smoothly

The initial rank-two oracle extraction used a regular-expression
escape that R rejected. A literal search recovered the shared
fixture recipe. R's `species_col` is a separate grouping field.
The fitted response key used for the paired table is `trait_col`.

## 10. Known Residuals

The numerical comparison covers fresh point predictions in the
tested separate-intercept families. It leaves new-data uncertainty,
additional fitted formulas, and the full package sweep open.
The pinned R wide-fit newdata uses the `trait` label. Julia
accepts both the established label and `response`.

## 11. Team Learning

Check an omitted grouping column separately from a present
column with an unseen label. Compare the returned table and
duplicate row keys separately from its numerical predictions.

## 12. Cross-Product Coverage

The label `does NOT cover` applies to training SE, other
latent designs, and DRM.
