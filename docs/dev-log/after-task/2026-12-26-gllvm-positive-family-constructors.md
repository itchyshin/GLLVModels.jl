# Exponential and zero-truncated Poisson workflows

## 1. Goal

Give Julia the familiar family constructor names and support the
paired wide examples through ordinary `gllvm`.

## 2. Implemented

`exponential()` and `truncated_poisson()` return the existing
Julia family objects. The wide formula accepts `responses(a, b)`
with separate intercepts. One latent axis also works with complete
or masked measurements. The truncated Poisson route accepts a
known offset. The parity guide includes executable examples in
both languages.

## 3a. Decisions and Rejected Alternatives

The zero-truncated Poisson response prediction reports the
underlying rate, as pinned R does. In Julia, `type = :mean` reports
the mean conditional on a positive count. The explicit log link for
`truncated_poisson()` accepts the R string and Julia link forms.
The new quoted wide exponential route refuses offsets, matching
R on that formula.

## 4. Files Touched

Changes are in `src/r_api.jl`, the Julia parity guide and
family references, the focused fixtures under `tools/r_oracle`,
and the parity and acceptance ledgers.

## 5. Checks Run

The reference R revision was
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. Both the clean
pin and the additive R naming candidate ran the rank-zero and
one-axis fixtures. Julia passed 38 rank-zero assertions and 25
wide latent assertions. The reused binomial fixture passed 42
checks on grouped, wide and masked input. Both guide blocks ran verbatim and
rendered from fresh R and Julia sessions. The largest difference
over six guide quantities was 3.90e-8. The ledger validated its
pinned keys and both deletion controls. The strict Julia build
matched six source hashes, rendered 39 pages and passed 25
navigation checks. The rendered API and family pages include the
new constructors. The examples used the R naming candidate. The
R website source had no changes in this checkpoint.

## 6. Tests of the Tests

Both R and Julia refuse a measured zero for each family. The
Julia wide formula refuses to use a measurement column as a
unit ID. The latent comparison includes a missing block in one
response, checks the fitted observation count and compares the
implied covariance so that rotation of the loadings is immaterial.

## 7a. Issue Ledger

The full goal remains active with 219 cases across 42 of 284
pinned API entries. The two constructors, tests of the shared
fitter and tests of prediction and Wald standard errors have
separate scoped entries.

## 8. Consistency Audit

The largest absolute likelihood difference across the latent
fixtures was 9.29e-6. The largest entry difference in the implied
covariance was 5.25e-5. For the masked truncated Poisson model
with an offset, the likelihood difference was 8.46e-9. The
rank-zero wide and long Julia fits gave exactly the same
coefficients and likelihood on both fixtures.

## 9. What Did Not Go Smoothly

The first R prediction check read the result as a numeric vector.
The method returns a table. The corrected fixture compares the
estimate column alongside its unit and response labels.

## 10. Known Residuals

The paired tests cover intercepts and one latent axis. Other
ranks, new-data prediction and other covariance structures
require separate checks. The native rank-zero zero-truncated
negative binomial model matches R when Julia explicitly requests
response-specific dispersion. The dispersion estimates agree
within 5.99e-7 and the likelihood within 7.96e-13. The public
constructor, its default dispersion behavior and its prediction
and inference routes still require checks.

## 11. Team Learning

Compare the estimate returned by the public prediction method
with the family inverse link on the same fitted predictor. A
truncated family can expose the underlying rate in its public
predictor and a conditional mean in its inverse link.

Memory receipt: D-392. Golden Set: complete rank-zero exponential
and truncated Poisson, complete and masked rank-one fits, known
count offset, response-scale rate and positive-count mean.

## 12. Cross-Product Coverage

The checked routes include quoted wide data and explicit long
selectors at rank zero, and quoted wide data at rank one.

`does NOT cover`

Other covariance structures, sampling, interval coverage or
the final two-site check for the complete inventory.
