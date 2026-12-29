# Coefficient and likelihood reports for the R Julia engine

## 1. Goal

Offer the pinned R Julia-engine coefficient and likelihood views
through ordinary Julia post-fit calls. Keep the existing
coefficient vector and scalar likelihood as the defaults.

## 2. Implemented

For the checked wide Gaussian and Poisson fits, use
`coef(fit; format = :r_list)` for the named intercept and
loading components. Use `loglikelihood(fit; format = :report)`
for the likelihood, parameter count and observation count.
The Poisson report takes the original response matrix to
count observations. Response labels can be supplied explicitly
for Poisson.

## 3a. Decisions and Rejected Alternatives

The explicit formats are read-only views of quantities from the
fit. The observation matrix supplies the report count. The
Poisson native likelihood still warns on nonconvergence.
An explicit report follows the checked R dispatch and returns
the stored likelihood without issuing that warning.

## 4. Files Touched

The ordinary methods live in `src/r_api.jl`. The paired
checks use `tools/r_oracle/bridge_postfit.R` and `.jl`.
The README, API page and paired guide link to the new calls.
The evidence is in the parity inventory and Unlazy ledger.

## 5. Checks Run

The 36 paired tests passed. Both tutorial examples ran and
rendered locally. All 23 compared values agreed to the
printed precision. Existing Gaussian variance and interval
tests passed 101 checks. Weighted and zero-weight Poisson
tests passed another 42. The clean pin and the R naming
candidate passed their formula-dispatch checks.

The strict local Julia build verified 26 file hashes, 39 HTML
pages, 25 navigation targets and the new paired guide link.
The existing R Julia-engine methods reference passed.

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`,
the Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`,
and reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The R methods received actual Julia-fitted payloads through
the pinned normalization and class dispatch. The formula
check replaces the JuliaCall transport endpoint and verifies
which matrix and model options the R frontend sends. Separate
checks compare fitted response labels, named intercepts and the
implied loading covariance. The covariance check is insensitive
to a latent axis sign change.

## 7a. Issue Ledger

Four added cases bring the ledger to 638 across 114 of 284
inventory keys. The export and S3 deletion controls passed.
Another 170 keys have no scoped case. DS26 holds the two
family checks.

## 8. Consistency Audit

The examples use ordinary namespaces and preferred `responses(...)`
and `unit` names. Julia preserves fitted response order. The
prediction probe confirms that matching by response and unit
labels is necessary when R reorders the training units.

## 9. What Did Not Go Smoothly

The first probe called the argument-free Poisson observation
counter. That fit requires the original count matrix for an
observation count. The new report takes the same matrix
explicitly, and the native method keeps its existing signature.

## 10. Known Residuals

The tests check the R formula and accessor dispatch and the
transported fitted payload independently. JuliaCall embedding,
broader coefficient and likelihood classes, and the public
Julia-engine prediction table remain open.

## 11. Team Learning

Compare fitted row labels before comparing prediction values.
On the checked Gaussian and Poisson fits, the next probe
compared 400 labeled cells per family and scale and found a
maximum difference of 5.33e-15. The DRM lane received that
finding along with the likelihood and coefficient contract.

Memory receipt: D-392 and the GLLVM Julia-engine post-fit agent log.
Golden Set: complete one-axis Gaussian and Poisson fits, distinct
response and unit order, coefficient coordinates, fit statistics
and native warning behavior.

## 12. Cross-Product Coverage

Complete unweighted wide Gaussian with `unique = false` and
Poisson log-link fits with one latent axis and response-specific
intercepts.

`does NOT cover`

JuliaCall embedding, additional families and structured fits,
or final full-inventory two-site acceptance.
