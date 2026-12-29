# Named Gaussian kernel SD priors in ordinary formulas

## 1. Goal

Fit the checked Gaussian named unique-SD prior through ordinary
wide and long Julia formulas and compare the objective with pinned R.

## 2. Implemented

The quoted Gaussian source route accepts the shared prior table in
`gllvmTMBcontrol`. A table containing only named unique-SD priors can
omit `coef`. The formula supplies its fitted response names. The
returned penalized fit retains the training columns for ordinary
`predict` and `fitted`.

## 3a. Decisions and Rejected Alternatives

Reuse the existing Gaussian source optimizer and Gamma density on
natural SD. The tested route fixes the observation SD and uses
complete data and rank-one, response-specific unique variance.
Long formulas skip the extra response-name keyword used by the
independent intercept-prior fitter. Direct native prior tables with
explicit names retain their existing positional interpretation.

## 4. Files Touched

The quoted formula adapter, the long formula forwarding check, source
prediction methods, two pinned oracle scripts, parity guide, API
reference, README and scoped inventory were updated.

## 5. Checks Run

The 34 paired checks, 17 existing formula checks and 30 source-prior
checks passed. The maximum gap was 1.76e-7 across likelihood, log
prior and objective, and 5.53e-8 for keyed training predictions.
The pinned oracle used gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. Both copied guide snippets ran and rendered. Their six criterion
values agree within 1.75e-7. The guide and receipts are in `../gllvm-runtime/named-kernel-prior-1229/`.

## 6. Tests of the Tests

Both oracles compute the Gamma contribution independently from
the two fitted SDs. The test checks unique and total covariance,
the returned criterion and keyed training predictions separately.
The empty control preserves the unpenalized fit. Unknown target
names, conflicting prior sources and a wrong explicit response
order are refused.

## 7a. Issue Ledger

Three case records now cover control admission, fitting and
conditional training prediction. The ledger has 1,298 cases
across 275 of 284 pinned keys. The nine assigned keys remain open.

## 8. Consistency Audit

Rose checked label ordering, the omitted coefficient selector and
prediction-frame retention on the penalized wrapper. The new
control table gets its response order from the formula. Explicit
labels on the existing direct-table interface remain positional.

## 9. What Did Not Go Smoothly

The long fit forwarded the independent intercept-prior label option
to the source fitter. The repair scopes that option to the independent
formula path. The initial prediction check also read the group
column as the response key. The final check selects both measured
keys directly.

## 10. Known Residuals

Fresh predictions, free observation scale, masked fits and mixed
ordinary prior tables need their own evidence. The final integrated
package run and both site builds are pending.

## 11. Team Learning

A paired prior fit must match the prior density as well as the
parameter index. Compare the data likelihood and prior contribution
before comparing their sum.

## 12. Cross-Product Coverage

Both engines fit the named single-kernel prior on the complete
wide and long examples. The scope does NOT cover multi-kernel prior
fitting or renewed MSPL development.
