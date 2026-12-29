# Ordinary Gaussian models with no latent axis

## 1. Goal

Fit the same ordinary Gaussian intercept and covariate models as pinned
gllvmTMB when the formula has no latent term.

## 2. Implemented

Wide Julia data use `responses(...) ~ 1` for one intercept per response.
Long data use `K = 0` with the ordinary fixed-effect formula. The fit
solves the observed-cell regression by pivoted QR. It estimates the
shared residual variance as the residual sum of squares divided by the
observed count. The returned Gaussian fit retains its response grid,
mask, design and offset for post-fit calls.

## 3a. Decisions and Rejected Alternatives

The model uses the existing Gaussian fit type and ML conventions.
The fit has no latent-mode optimisation. A rank-deficient observed
design or a zero residual variance has no ordinary interior fit and
is refused. Julia's existing explicit-offset convention remains
available. The paired R cases use no offset.

The ordinary ANOVA reports the likelihood ratio when the first
latent term is added and withholds the rank-step p-value, as pinned
R does. Julia retains the fitted rank zero in its table.

## 4. Files Touched

The exact fit and retained-data methods are in
`src/families/aghq_gaussian_fit.jl`. The wide entry is in
`src/r_api.jl`. The response-intercept wrapper forwards the
fit's convergence record. The paired fixture, parity guide,
post-fit reference, README and ledgers describe the checked routes.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
It and the additive R naming candidate produced identical reference
files. The 69 focused Julia assertions passed on intercepts, a shared
slope, measured-cell counts, predictions, intervals and refusal cases.
The native ANOVA suite passed 61 checks, and the Gaussian formula
and fitter regressions passed 219 checks. All 12 seeded bootstrap
refits produced usable fits. Both guide blocks ran and rendered in
fresh sessions. Five guide values agreed within 6.15e-6. The inventory
passed both deletion controls. Existing boundary likelihood-ratio
and loading-alignment helpers passed 58 more comparisons with pinned
R, on plain numeric likelihoods and positional loading matrices.
The strict Julia site matched seven source hashes and passed checks
on 39 rendered pages and 25 navigation targets. The references show
the verified fitted and ANOVA routes. R website source was unchanged.

## 6. Tests of the Tests

The paired prediction check joins values by unit and response.
The masked regression uses a shared covariate and drops only the
specified response cells. Replacing a measured value after fitting
invalidates the fitted-data interval calculation. The guard tests
include aliased columns, zero residual variance and an explicit
request for latent integration when no axes are present.

## 7a. Issue Ledger

The full parity inventory remains open with 258 scoped cases across 53
of 284 pinned entries. The ledger records separate
scopes for fitting, likelihood, observation counts, prediction,
Wald and profile intervals, and the first-latent comparison.

## 8. Consistency Audit

The largest rank-zero likelihood difference was 1.80e-9 across
the matched formulas. The maximum fixed-effect Wald standard
error difference was 8.73e-8. The checked first-intercept profile
endpoints agreed within 5e-5. The guide's measured-cell count
was 160 in both engines.

## 9. What Did Not Go Smoothly

The retained Gaussian prediction and inference paths previously
called the positive-rank integration adapter to check input
identity. Rank zero uses the same stored-data identity check
without asking that adapter to create an empty mode.

## 10. Known Residuals

These comparisons cover ordinary Gaussian ML with a shared
residual variance. Other rank-zero covariance structures and
link or family combinations require their own checks. The next
diagnostic fixture is pinned on the masked fit. R returns 160
successful and 20 missing-response residual rows, with a separate
12-row fit-health table. Those report shapes have yet to be matched
in Julia.

## 11. Team Learning

Retain the observed design alongside a closed-form fit. The
absence of latent variables does not remove the need to
verify the original response grid and mask during inference.

Memory receipt: D-392. Golden Set: complete response intercepts,
complete and masked shared-slope fits, original-data prediction,
fixed-effect intervals and the first-latent comparison.

## 12. Cross-Product Coverage

The paired evidence covers the stated ordinary Gaussian rank-zero
formulas and their fitted prediction and inference calls.

`does NOT cover`

Other covariance structures, R Julia-bridge dispatch, or the
remaining R–Julia parity inventory.
