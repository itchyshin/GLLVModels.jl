# Wide Delta variational fitting with a shared predictor

## 1. Goal

Fit Delta Lognormal and Delta Gamma through ordinary wide `gllvm`
and compare the standard logit/log model with pinned R.

## 2. Implemented

Both constructors use the existing Julia family markers for the
standard model. With `integration = :va`, occurrence and positive
amount share a linear predictor. Each response has its own scale.
Measured zeros contribute to occurrence and missing cells stay
out of both terms. The fitted table records log SD for Delta
Lognormal and log dispersion for Delta Gamma.

## 3a. Decisions and Rejected Alternatives

Use the R parameterization for this explicitly selected fit.
The positive Gamma shape is `1 / φ²` and the fitted coordinate
is `log(φ)`. The existing Julia matrix likelihood retains its
predictor and dispersion defaults.

## 4. Files Touched

`src/va_delta.jl` reuses the binomial occurrence and Gamma
amount kernels. The new ordinary constructors and dispatch
select the model. The paired fixtures, score tests, API page,
parity guide, README and math note cover both families.

## 5. Checks Run

Six pinned fits passed 192 Julia checks and 42 separate
score checks. Another 868 distinct adjacent checks passed.
The largest paired ELBO and natural scale differences were
2.38e-8 and 4.11e-6. The exact tutorials both ran and rendered.
The tutorial Gamma dispersion differed by 2.11e-6. The absolute
derived Gamma shape difference was 9.83e-5, or 1.13e-5 relative.
That exceeded the initial absolute threshold of 5e-5. The strict
Julia site verified 20 source hashes, 39 pages, 25 navigation
targets and both constructor links. Existing R references passed.

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
The reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The positive-part checks differentiate a separate expression
for each family. The scored zero cases test that the amount
scale derivative is zero. The retained-coordinate checks
compare the objective and gradients at pinned R posterior
coordinates. The paired fits compare the implied covariance
and the joint score-by-loading product.

## 7a. Issue Ledger

The two constructors and the scoped fit and post-fit cases
bring the ledger to 593 checked cases across 110 of 284
entries. Another 174 entries have no scoped case. Both inventory
deletion controls passed. DS22 preserves the absolute shape
comparison under the default optimizer.

## 8. Consistency Audit

The Gamma point table keeps `log_phi_gamma_delta` in response
order. The tutorial converts it to shape. The Lognormal point
table keeps `log_sigma_lognormal_delta` in response order.
Both guides use `responses(...)` and `unit`.

## 9. What Did Not Go Smoothly

The tutorial Gamma shape transform amplified small fitted
dispersion differences. On the same input, the pinned R
default was 1.38e-4 away from the Julia shape. R with an
explicit `nlminb` tolerance of 1e-13 reduced the difference
to 2.60e-5. The exact tutorial keeps the original optimizer,
and the tighter fit is recorded separately.

## 10. Known Residuals

The checked model uses standard logit/log links. The
Poisson-link type and the tested alternative links are
refused by both fitters. The default-solver Gamma shape
target, remaining variational families, fixed-effect VA-Wald,
full package suite and final two-site acceptance stay open.

## 11. Team Learning

For a reported quantity that applies a nonlinear transform
to a fitted parameter, compare the fitted coordinate and the
reported value separately. An explicit tolerance check can
separate optimizer stopping from a parameterization mismatch.

Memory receipt: D-392 and the GLLVM Delta variational agent log.
Golden Set: measured zero, positive amount, missing unit and
cells, both latent ranks, occurrence and amount scores.

## 12. Cross-Product Coverage

Standard wide Delta Lognormal and Delta Gamma variational fits
with rank one and rank two and response-specific amount scales.

`does NOT cover`

Other links or optimizer tiers, fixed-effect VA-Wald,
calibration or final two-site acceptance.
