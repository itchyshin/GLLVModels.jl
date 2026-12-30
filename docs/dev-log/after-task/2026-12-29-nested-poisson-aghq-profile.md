# Nested Poisson unique-variance profiles

## 1. Goal

Verify the ordinary wide and long Poisson AGHQ workflow for the archived unique-variance profile. Use R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96` and preserve the existing loadings-only fitting route.

## 2. Implemented

Reused owner commit `2ebd3eacd245301296a6ef64b8ac69e718d8cf9a`. The Julia formula front door admits one shared axis and independent response-level unique Gaussian effects with explicit quadrature. The fit retains the response keys. The profile preserves supplied grid values and reports a fitted variance at the numerical floor as zero.

## 3a. Decisions and Rejected Alternatives

Retain an active-boundary refit only when it converges, improves the same quadrature likelihood, and passes a one-sided probe. The default profile follows the pinned R admission check. The archived loadings-only profile remains available with `rule=:native`, fixing the other unique variances at zero.

## 4. Files Touched

The fitter and public formula adapter live in `src/families/aghq_poisson_fit.jl` and `src/r_api.jl`. The paired test, CSV fixture, and R recorder are in `test/auto/`, `test/fixtures/`, and `tools/r_oracle/`. The README, API reference, and profile tutorial describe the scoped public route. The likelihood and boundary criteria are recorded in the nested Poisson boundary decision note.

## 5. Checks Run

Focused Julia command from the worktree, using one Julia and one BLAS thread:

```sh
julia --startup-file=no --project=. -e 'include("test/auto/test_aghq_psi_profile_parity.jl"); include("test/test_aghq_public_poisson.jl"); include("test/test_aghq_poisson.jl")'
```

All 206 assertions passed. The pinned R and naming-candidate profile CSVs matched the checked fixture byte for byte. The Julia profiled NLLs at zero and 0.02 were 268.842627033831 and 268.892218994685. The R values were 268.84262703382 and 268.89221899498. The full test suite and the documentation sites are final integration gates.

## 6. Tests of the Tests

An independent profile evaluation at the same fixed coordinates verified the above-floor `better_than_fit` status. The long fixture reverses the rows and validates response identity and the retained grid. Refusal tests exercise weights, missing responses, repeated cells, and the default loadings-only profile selector.

## 7a. Issue Ledger

The proposed evidence for `aghq_psi_profile` is the paired test, R recorder, and profile tutorial. The coordinator owns the shared inventory and the final integration revision.

## 8. Consistency Audit

The new example shows the same complete Poisson design in wide and long layouts with 15 quadrature nodes. Existing loadings-only fits pass their targeted tests. Integration still needs the rendered sites and system audit.

## 9. What Did Not Go Smoothly

The interior optimizer could stop slightly above the floor even though a boundary refit improved the same objective. The initial grid then omitted zero when the estimate was added automatically. The exact same fitted fixture verifies both changes together.

## 10. Known Residuals

The pinned R fit prints a health warning independently of its nested profile optimizer status. The test compares fitted likelihood and profile fields, with no claim of general fit-health parity. This work does NOT cover weighted, incomplete, ranked higher than one, or long-offset nested fits.

## 11. Team Learning

Check the original numerical optimizer result, the active-boundary refit, and the profile grid separately. Snapping only the printed estimate can hide a fit that did not reach the best likelihood.

## 12. Cross-Product Coverage

The verified public route is rank-one nested Poisson in ordinary Julia and pinned R, using equivalent complete wide and long formulas. The R recording command is included in the recorder header. No R package code changed.

This paired profile evidence does NOT cover higher ranks, case weights, missing responses, or long-format offsets.
