# Ordinary Gaussian covariance bootstrap

## 1. Goal

Make the Gaussian unit covariance bootstrap available on the ordinary
`gllvm` formula fit. Compare the estimate, replicated draws and
percentile limits with pinned R.

## 2. Implemented

`bootstrap_Sigma(fit; rule = :gllvmtmb)` on the checked wide fit uses
the retained response grid and the existing multi-summary bootstrap.
It returns the unit covariance, correlation and communality together.
The seeded path draws all latent scores in fitted unit-level order and
then the observation errors in model row order.

The ordinary wide call selects the Julia observation covariance table
by default. Its estimates and intervals match the existing direct
matrix-fit call with the same retained design.

## 3a. Decisions and Rejected Alternatives

Keep the unit and observation covariance estimands separate. In the
checked `unique = false` model, the R unit matrix contains the loading
cross-product alone. The native Julia table adds observation variance
to that matrix. The explicit report preserves the achieved coverage
ceiling when the requested replicate count is too small.

## 4. Files Touched

The ordinary wrapper lives in `src/r_api_bootstrap_sigma.jl`. The
existing bootstrap driver accepts an internal draw source. The
paired oracle, native regression and interval guide exercise the
new call and the original native table.

## 5. Checks Run

Both pinned R builds reproduced the same fixtures on complete
rank-one data in forward and reverse input order. All 50 paired
assertions and 12 native assertions passed. The exact wide and long
guide formulas ran in clean R and Julia processes. The local Julia site passed 39 rendered pages and 25 navigation targets. The paired guide, exact help signature and both report links were checked.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.

## 6. Tests of the Tests

Reverse input order while keeping the same numeric unit levels.
Check exact seed assignment at shared fitted parameters before
comparing results from independent refits. Check that the native
observation variance remains on the reported diagonal and that the
explicit rule refuses an absent tier.

## 7a. Issue Ledger

One scoped case brings the inventory to 1,174 cases on 248 of 284
pinned keys. The deletion controls passed. Thirty-six keys still
have no scoped case.

## 8. Consistency Audit

An independent normal-stream replay at shared fitted coordinates
matched 2,400 pinned R draws within 1.2e-14. Refitting the eight
pinned datasets reproduced the unit covariance matrices within
5e-6. The public checks also cover both CI endpoints, the failed
count and the available communality sample size.

## 9. What Did Not Go Smoothly

The DGP can give the same fitted likelihood after reversing input
rows without keeping the same seed-to-row assignment. The fit stores
the submitted row order while the pinned engine indexes unit scores
by sorted numeric levels. The paired fixture checks both orders.

## 10. Known Residuals

The explicit public route covers complete wide rank-one Gaussian
data with one unit per table row and numeric unit labels. The long
formulas check the fitted likelihood. The report still needs direct
long-fit, other covariance tier, and other family tests. The full
package suite remains open.

## 11. Team Learning

Test the bootstrap in three stages. Compare raw simulated observations
at common fitted parameters. Compare independent refits on the same
draws. Compare the final summary when each engine draws and refits
through its own public calls.

Memory receipt: D-392 and the local 2026-12-28 AGENT_LOG entry.
Golden Set: complete wide Gaussian rank one, reversed input, native
observation covariance, and pinned covariance, correlation and
communality summaries.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to spatial, phylogenetic,
replicated and non-Gaussian bootstrap routes and to interval coverage
outside the arithmetic ceiling.
