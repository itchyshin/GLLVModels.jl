# Fresh count simulation from retained fits

## 1. Goal

Draw Poisson and grouped binomial counts for stacked new rows
from the verified ordinary retained wide and long models.

## 2. Implemented

The simulator uses fitted latent scores on known units. Missing
and unseen unit labels use the response intercept. Both settings
of the conditioning flag use the same predictors on fresh rows.
Groups with varying fitted binomial trials take positive integer
totals from the incoming `weights` column. The Poisson branch
ignores that column.

## 3a. Decisions and Rejected Alternatives

Match the pinned R output shape on singleton requests. Two draws
on a one-row table give a two-row, one-column matrix. Multiple
fresh rows give one column per draw. Require explicit fresh
trial totals when fitted totals vary.

## 4. Files Touched

The fresh branch is in `src/r_api_count_missing.jl`. The R
and Julia oracles are `tools/r_oracle/retained_fresh_simulation.{R,jl}`.
The ordinary simulator help, parity guide and README show the call.
The covariance and morphometrics guides now use the ordinary
zero-mean fitting call in both data layouts.

## 5. Checks Run

Pinned gllvmTMB `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and the R naming candidate agree on eight fresh simulation
outputs. Julia passed 162 paired and native fresh checks. The
retained training simulator passed all 782 checks after the
eight old blanket fresh-refusal checks moved to the positive
fresh suite.

The covariance and morphometrics examples passed 38 checks.
Each fits 1,200 values, with the same likelihood and covariance
from the original route, the ordinary matrix formula, and
the ordinary long formula. Zero mean and shared observation
variance are explicit in the examples.

The copied Poisson guides match all 12 fresh draws. The strict
Julia site passed 39 pages, 26 navigation routes and 679 exact
inputs. The retained R site matches 369 pages and 382 inputs.
Receipts are in `../gllvm-runtime/retained-fresh-sim-1229/` and
`../gllvm-runtime/zero-mean-reader-1229/`.

## 6. Tests of the Tests

The paired fresh table repeats a unit and response with different
trial totals, supplies an unseen unit and a missing unit, and
separately queries a wholly unmeasured fitted unit. The test
replays the sampler from the pinned link predictors and verifies
the one-versus-two draw prefix through the public calls.

## 7a. Issue Ledger

Wide and long fresh count simulation now have a scoped case on
the registered simulation method. The accepted defaults and
measured-row behavior of the training sampler have their own
test entries.

## 8. Consistency Audit

The Julia branch accepts a preferred `response` input column for
both layouts, and the existing `trait` spelling for wide-fit new
data. The pinned R wide method still requires `trait` in those
fresh rows. The long data in the fitted and prediction examples
use `unit` and `response` in both languages.

## 9. What Did Not Go Smoothly

The R naming candidate keeps the pinned wide-fit prediction
field. Renaming the fresh wide key to `response` in that candidate
failed at the public predictor. Using the actual retained field
made all wide and long comparisons reproducible.

## 10. Known Residuals

The checked scope is fresh Poisson and binomial on ordinary
retained fits. NB1, NB2 and Gamma training simulation stays
available. Fresh simulation for those families and the full
package gate remain open. Pinned R rounds fractional fresh trials,
substitutes one for invalid trials, and can reuse varying fitted trials
by position on an equal-length table. Julia requires explicit valid
totals for varying trials.

## 11. Team Learning

Check a new-data sampler's trial totals and row keys independently
of the probabilities. Include a single-row request in the shape
tests when a reference implementation simplifies matrices.

## 12. Cross-Product Coverage

The scope label `does NOT cover` applies to fresh distribution
inference, specialized latent fits and DRM.
