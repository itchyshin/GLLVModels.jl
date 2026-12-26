# Qualified Gaussian fitting, intervals and variance shares

## 1. Goal

Match the R calling pattern for the first one-row-per-unit Gaussian workflow.
This checkpoint belongs to the full GLLVM R-Julia API goal.

## 2. Implemented

`GLLVModels.R.gllvm` fits the tested wide Gaussian formula with trait
intercepts and a single latent term. The fitted object retains training data.
For `unique = false`, `GLLVModels.R.confint` accepts the R `b_fix[i]`
selectors and defaults to a likelihood profile. For `unique = true`,
`GLLVModels.R.VP` reports R's three named variance shares using the residual
SD fixed before optimization.

## 3a. Decisions and Rejected Alternatives

The qualified fitter uses Julia's existing name `gllvm`. The
`R` namespace describes its calling conventions, and Julia
performs the fit.

Shinichi approved matching the three R columns in the qualified R-facing
method. He approved combining the diagonal terms in the two-column native
`GLLVModels.VP(::GllvmFit)` result. With one observation per unit, the
native fit estimates the combined diagonal variance. The R-facing fit
can report the two diagonal contributions because it fixes one of them
at the R convention before optimization.

The quoted Julia expression and a Tables-compatible input are the local
calling conventions for this workflow. The two fixtures are deliberately
small. Repeated units and additional formula terms need separate checks.

## 4. Files Touched

- `src/r_api.jl`, `src/GLLVModels.jl` and `src/deprecated_aliases.jl`
- `test/auto/test_r_api_confint.jl` and `test/auto/test_r_api_vp.jl`
- The carried-over inventory, evidence notes and tutorials under
  `docs/design/r-julia-api/`, with the generators and probes under
  `tools/r_oracle/`
- `README.md`, `docs/src/gllvmtmb-parity.md`, `docs/dev-log/check-log.md`,
  `news/2127-vp-gaussian.md` and this report

## 5. Checks Run

The pins were gllvmTMB 0.9.3 at
`217a2e6b3408e050da44018af4387ef4a8a3dc96` and the Julia base
`0425eade529ba63ace3b0c84670b230961e5eddf`. The runtime was R
4.5.3 and Julia 1.13.5 on arm64 macOS. The installed R namespace
had 192 exports and 92 distinct S3 methods.

The first Gaussian profile endpoints differed by at most 2.37e-5.
The Wald endpoints differed by at most 7.43e-6.
On the four-trait VP fixture, the largest difference in the three R-facing
variance shares was under 2e-6. Both likelihoods and the
implied covariance matrices were checked on the matched inputs.

The four focused Julia testsets passed 90 checks in all. The R probes passed
from clean sessions, and both paired tutorials ran and rendered to HTML
after the Julia name changed to `gllvm`. The inventory and reader-surface
checks passed. The full Julia package and documentation site builds are
later gates for the parity goal.

The existing Julia interval suite passed 199 checks and the two-level suite
passed 142. The next covariance checkpoint passed 47 Julia checks on the
combined VP and covariance path and 33 more against the R covariance
oracle. R returned the same unit covariance decomposition fields in both
cases. The fixed observation residual appears in VP while the unit
covariance contains the loading and per-trait diagonal variance.

The commands and exact pins are in [the API checkpoint](../../design/r-julia-api/README.md).

## 6. Tests of the Tests

Removing an export or a distinct S3 method made the inventory check fail.
The interval tests use a fixture where a Wald interval differs from a
profile interval at the same confidence level. They reject a second selector
or replacement training data and exercise the warning path with deliberately
incomplete bounds. The VP tests check the column order and the entire
implied covariance matrix from the R pin.

## 7a. Issue Ledger

- #2127 has a local candidate for one-row-per-unit Gaussian fits.
- #2080 and #2081 still own their closing-run changes. The qualified
  fixed-effect route calls the existing native inference methods.
- #1669, #2112, #2113 and #1649 remain with the closing run. #2110 is held
  under D-394.

## 8. Consistency Audit

The independent review checked the residual decomposition and profile
defaults. It identified misleading labels from duplicate keywords,
substitution of retained data, and omitted-unit and interval-warning
differences. The qualified methods now check these cases. The two
tutorials use the same data and the same model on each side.

## 9. What Did Not Go Smoothly

The system R lacked the spatial dependencies for the pinned package.
A private R 4.5.3 environment allowed the exact source to build and
the two matched calls to run.

## 10. Known Residuals

The full namespace ledger is open. Remaining interval work includes
omitted selectors, other target classes, bootstrap and per-trait-variance
fits. Remaining model work includes repeated groups, structured terms,
prediction, simulation, diagnostics and plots. See the exact contract
scope in the API checkpoint.

## 11. Team Learning

Variance-share equality depends on the fitted model's residual convention.
Use the full implied covariance as a second check when loading signs or
rotations can differ.

Memory receipt: the GLLVM load-first manifest, D-392, D-394, the transferred
G-item report and the source pins established the scope. Exact PR head
checks kept the closing-run work outside this candidate.

Golden Set: focused controls exercised duplicate selectors, replacement
training data and deletion of a required ledger row.

## 12. Cross-Product Coverage

The tested cells are wide, complete Gaussian data with one observation per
unit and one latent axis. Qualified intervals cover selected fixed effects
with a shared residual. The VP check covers the fixed residual convention
with per-trait diagonal variances. This checkpoint does NOT cover the
remaining response families, repeated groups or other fitted classes.
