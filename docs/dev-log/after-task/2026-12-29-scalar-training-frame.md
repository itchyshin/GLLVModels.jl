# Retained NB1, NB2 and Gamma training data

## 1. Goal

Extend ordinary Julia training frames, model matrices and terms to
retained NB1, NB2 and Gamma formulas in wide and long data.

## 2. Implemented

The existing retained-fit accessors now include these scalar families.
They report the measured outcomes, the response-intercept design and
the fitted fixed-effect terms. They use the same fitted row order as
the checked Poisson and binomial reports.

## 3a. Decisions and Rejected Alternatives

The public fit opt-in remains `keep_data = true`. The Gamma examples
request `disp_group = :response` to match R. Omission keeps Julia's
shared Gamma shape. The training design is identical under either
choice. The rank-one NB2 fits have a boundary verdict in R, so those
checks cover their training reports and keep the optimizer verdict
separate.

## 4. Files Touched

The change extends `src/r_api_count_missing.jl`. The paired oracle is
`tools/r_oracle/scalar_training_frame.{R,jl}`. The paired guide is in
`docs/src/gllvmtmb-parity.md`. The local check log and parity ledgers
record the new cases.

## 5. Checks Run

The exact gllvmTMB pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Pinned R and the naming candidate produced 96 byte-identical outputs.
Julia 1.13.5 passed 354 assertions over 18 fitted cases. Both layouts
use 355 measured outcomes and three fixed-effect columns. The two
rank-one NB2 cases pass the frame, design and terms tests. Julia
warns of a Poisson limit and reports convergence, while R reports
a boundary. Their likelihood differences of 1.17e-6 and 2.50e-6 are
diagnostic. The other 16 fits passed their likelihood comparisons.

The copied guide examples ran in clean R and Julia sessions. The
largest cross-engine guide likelihood gap was 1.89e-9. The adjacent
binomial and Poisson reports passed 227 and 89 checks, respectively.

Julia Documenter rendered 39 pages with 26 navigation targets
and 679 verified source hashes. The scalar guide, public help and
earlier count sections passed the rendered audit. The retained R
site has 369 pages and matches all 382 current inputs. Receipts are
in `../gllvm-runtime/scalar-training-frame-1229/`.

## 6. Tests of the Tests

The input tests independently reverse the wide response columns and
shuffle the wide and long rows. Both missing policies exclude the
five unmeasured cells but retain measured NB zeros. Changing a
returned frame or matrix leaves a later call intact. The Gamma
control varies the shape model while checking that the fitted design
and measured frame stay identical.

## 7a. Issue Ledger

TF8 records the tested layouts and fit classes. Eighteen scoped
cases were added to existing frame, matrix and terms registrations.
The broader training-design and full inventory gates stay open.

## 8. Consistency Audit

The retained constructors admit an intercept for each response.
Neither the dispersion grouping nor the presence of a latent term
changes those fixed-effect columns. The independent review checked
these guards and the native and R-facing names. A separate retained-score probe checked NB1 and Gamma modes on eight
layout and policy combinations. After sign alignment the largest score
gap is 4.21e-6. The maximum gap in the implied loading-by-score term
is 2.65e-6. Pinned R omits the wholly unmeasured unit on wide drop
and returns its zero score on include and long drop.

## 9. What Did Not Go Smoothly

A copied guide variant replaced Gamma in the wide NB call but left it
in the long call. The runner caught the resulting positive-support
error on measured count zeros. The corrected copies replace the
family in both calls.

## 10. Known Residuals

The grouped NB2 convergence classification differs at the checked
rank-one boundary. Retained latent scores, richer fixed designs and
replay across other fitted classes remain open. A full candidate
package sweep still needs to run after integration.

## 11. Team Learning

Dispersion groups can change the fitted likelihood without changing
the fixed-effect design. Test the training report and the fitted
likelihood separately. D-392, ReproGraph and path-specific
preflights supplied the scope, source hashes, and ownership checks.

## 12. Cross-Product Coverage

The checked evidence covers ordinary retained NB1, NB2 and Gamma
intercept designs. The label `does NOT cover` applies to weighted
likelihoods, covariate-dependent dispersion, variational fits,
latent-score inference and interval calibration.
